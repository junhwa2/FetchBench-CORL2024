"""Batched robot point cloud for the lazy KB expander (2026-11-27, new file).

Replaces the per-row pykin FK + trimesh surface sampling + open3d voxel of FetchMeshCuroboGO.gen_pc_from_pykin_robot with
(a) one surface sampling per link cached in the link frame (same area-proportional share of the point budget, incl. the wrist
cam box), (b) a numpy batched FK over all rows of an expansion and (c) one torch voxel pass over the whole batch.
Checked offline (scratchpad/robot_pc_batch_proto.py, 300 random q): link frames match pykin to 2e-15; the voxelised clouds have
the same point count as the open3d path and NN max 1.3 mm (voxel 15 mm); 64 rows in 42 ms (0.66 ms/row) vs 4.5 ms/row per row.
"""
import numpy as np
import torch


class BatchFK:
    """Base-frame link poses (B,4,4) for a batch of 7-dof configurations, built from the pykin joint chain base -> eef.
    Links off the actuated chain (hand, fingers, ...) are constant offsets from their chain ancestor, captured from the pykin
    state at build time (so build it after set_transform(...) + open_gripper())."""

    def __init__(self, rob, links, geom="collision"):
        self.links = list(links)
        joints = {j.parent: j for j in rob.joints.values() if j.dtype == "revolute"}
        chain, link = [], rob.base_name
        while link in joints:
            j = joints[link]
            assert np.allclose(j.axis, [0, 0, 1]), (j.name, j.axis)
            chain.append((j.child, np.asarray(j.offset.h_mat, np.float64)))
            link = j.child
        self.chain = chain
        self.chain_links = [c[0] for c in chain]
        parent = {j.child: j.parent for j in rob.joints.values()}
        info = rob.info[geom]
        self.rel = {}
        for l in self.links:
            if l in self.chain_links:
                continue
            anc = l
            while anc not in self.chain_links:
                anc = parent[anc]
            self.rel[l] = (anc, np.linalg.inv(np.asarray(info[anc][3], np.float64)) @ np.asarray(info[l][3], np.float64))

    def __call__(self, Q):
        Q = np.asarray(Q, np.float64)[:, :len(self.chain)]
        B = len(Q)
        T = np.tile(np.eye(4), (B, 1, 1))
        out = {}
        for i, (child, off) in enumerate(self.chain):
            c, s = np.cos(Q[:, i]), np.sin(Q[:, i])
            R = np.zeros((B, 4, 4))
            R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c; R[:, 2, 2] = 1.0; R[:, 3, 3] = 1.0
            T = T @ off @ R
            out[child] = T
        for l, (anc, rel) in self.rel.items():
            out[l] = out[anc] @ rel
        return {l: out[l] for l in self.links}


def bound_mask(xyz, bound):
    """Same selection as FetchMeshCuroboGO._filter_pc for one PC_BOUND_TYPE entry (xyz: (N,3) torch)."""
    if "center" in bound:
        c = torch.tensor(bound["center"], device=xyz.device, dtype=xyz.dtype)
        return (((xyz - c) ** 2).sum(1) <= float(bound["radius"]) ** 2) & (xyz[:, 2] >= float(bound["z_min"]))
    (x0, x1), (y0, y1), (z0, z1) = bound["x"], bound["y"], bound["z"]
    return ((xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1) & (xyz[:, 2] >= z0) & (xyz[:, 2] <= z1))


def voxel_batch(xyz, row, voxel, B):
    """Per-row voxel downsample of a batch: mean of the points in each (row, floor(p / voxel)) cell, like open3d
    voxel_down_sample. xyz (N,3) float32 torch, row (N,) int64 in [0, B). Returns a list of B (m_b, 3) tensors."""
    if len(xyz) == 0:
        return [xyz[:0] for _ in range(B)]
    g = torch.floor(xyz / voxel).to(torch.int64)
    g = g - g.min(0).values
    nx, ny, nz = (g.max(0).values + 1).tolist()
    key = ((row * nx + g[:, 0]) * ny + g[:, 1]) * nz + g[:, 2]
    u, inv = torch.unique(key, return_inverse=True)
    acc = torch.zeros(len(u), 3, device=xyz.device, dtype=xyz.dtype).index_add_(0, inv, xyz)
    cnt = torch.zeros(len(u), device=xyz.device, dtype=xyz.dtype).index_add_(0, inv, torch.ones(len(xyz), device=xyz.device, dtype=xyz.dtype))
    pts = acc / cnt[:, None]
    r = u // (nx * ny * nz)                       # row of each cell (keys are row-major)
    counts = torch.bincount(r, minlength=B).tolist()
    return list(torch.split(pts, counts))          # torch.unique output is sorted -> cells already grouped by row


def transform_batch(cache, poses, device):
    """cache: [(frame, (k,4) homogeneous float32 points in that frame)], poses: {frame: (B,4,4)} -> (xyz (N,3), row (N,))."""
    xs, rows = [], []
    B = None
    for frame, ph in cache:
        H = torch.as_tensor(poses[frame], device=device, dtype=torch.float32)
        B = H.shape[0]
        p = torch.as_tensor(ph, device=device, dtype=torch.float32)
        xs.append(torch.einsum("bij,nj->bni", H, p)[..., :3].reshape(-1, 3))
        rows.append(torch.arange(B, device=device).repeat_interleave(len(p)))
    return torch.cat(xs), torch.cat(rows), B
