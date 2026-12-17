## scene config 생성
python scripts/generate_scene_yaml.py --asset-root asset_release_v1.4/Task_260513_60_111/benchmark_val --output-dir InfiniGym/isaacgymenvs/config/scene/benchmark_val_v1.4
python scripts/generate_scene_yaml.py --asset-root asset_release_v1.4/Task_260513_60_111/benchmark_eval --output-dir InfiniGym/isaacgymenvs/config/scene/benchmark_eval_v1.4

## obstruction data 생성 방법
export PYTHONPATH=/home/jo/HJ/FetchBench-CORL2024/InfiniGym:$PYTHONPATH
export ASSET_PATH=/home/jo/HJ/FetchBench-CORL2024/asset_release_v1.4
ln -sfn Task_260513_60_111 $ASSET_PATH/Task
ls -la $ASSET_PATH/Task # 어디를 가리키고 있는지 확인 가능

cd InfiniGym/
python isaacgymenvs/obs_data_gen.py task=FetchMeshCuroboGO scene=benchmark_eval_v1.4/RigidObjLayerShelf_0 headless=False task.obs_data_gen.obs_path=Obstruction_layershelf_test task.env.cam.num_cam=1 task.obs_data_gen.pc_new_id_method=valid

## obstruction data 확인 및 metadata 생성
cd scripts/
python validate_and_build_obs_metadata.py --root ../asset_release_v1.4/Obstruction_layershelf_test/benchmark_eval --skip-preview

## VORM evaluation
edit third_party/VORM/src/config.yaml first

conda activate vorm
cd third_party/VORM/src
python test_fast.py --obstruction_root ../../../asset_release_v1.4/Obstruction_260908_60_111_test --output_root ../../../logs/20260914_vorm_obstruction_test --batch_size 128 --amp

cd ../../../
python pred_stat.py --pred_root logs/20260914_vorm_obstruction_test --method vorm


## baseline evaluation
python eval.py --obstruction_root asset_release_v1.4/Obstruction_260910_60_111_test --method fcl --robot_geom urdf --pitch 0.01
python eval.py --obstruction_root asset_release_v1.4/Obstruction_260910_60_111_test --method occ --robot_geom urdf --pitch 0.01
python eval.py --obstruction_root asset_release_v1.4/Obstruction_260910_60_111_test --method grn
python eval.py --obstruction_root asset_release_v1.4/Obstruction_260910_60_111_test --method cbn --robot_to_model_t -0.7 0.0 -0.1 // best
python eval.py --obstruction_root asset_release_v1.4/Obstruction_260910_60_111_test --method cbn
python eval.py --obstruction_root asset_release_v1.4/Obstruction_260910_60_111_test --method scn --robot_to_model_t -0.7 0.0 -0.1 // best
python eval.py --obstruction_root asset_release_v1.4/Obstruction_260910_60_111_test --method scn

## sim run
export PYTHONPATH=/home/jo/HJ/FetchBench-CORL2024/InfiniGym:$PYTHONPATH
export ASSET_PATH=/home/jo/HJ/FetchBench-CORL2024/asset_release_v1.4
ln -sfn Task_260513_60_111 $ASSET_PATH/Task
cd InfiniGym/

python isaacgymenvs/eval.py task=FetchMeshCuroboGORun scene=benchmark_eval_v1.4/RigidObjDesk_0


python isaacgymenvs/obs_data_gen.py task=FetchMeshCuroboGO scene=benchmark_eval_v1.4/RigidObjLayerShelf_0 headless=True task.obs_data_gen.obs_path=Obstruction_260915_sam3d_test task.env.cam.num_cam=1 task.obs_data_gen.pc_new_id_method=valid

conda activate sam3d-objects
python demo_fetchbench_sam3d.py --obs_root ../../asset_release_v1.4/Obstruction_260915_sam3d_test --out_root ./Obstruction_260915_sam3d_test --save-overlay --save-raw
python demo_fetchbench_sam3d.py --obs_root ../../asset_release_v1.4/Obstruction_260915_sam3d_test --out_root ./Obstruction_260915_sam3d_test_ds0 --save-overlay --save-raw --no-icp

python eval.py --obstruction_root asset_release_v1.4/Obstruction_260915_sam3d_test --method sam3d --sam3d_root third_party/sam-3d-objects/Obstruction_260915_sam3d_test --robot_geom urdf --pitch 0.01
