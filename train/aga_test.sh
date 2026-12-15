yaml_config=../config/HCMTL.yaml
script=stl.py
config=merged_sf_stl_test
gpu_count=4
run_num=0
device=$((gpu_count - 1 - (run_num % gpu_count)))
echo "run_num: $run_num, device: $device"
python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &

yaml_config=../config/HCMTL.yaml
script=smtl.py
config=merged_sf_smtl_test
gpu_count=4
run_num=1
device=$((gpu_count - 1 - (run_num % gpu_count)))
echo "run_num: $run_num, device: $device"
python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &

yaml_config=../config/HCMTL.yaml
script=hmtl.py
config=merged_sf_hmtl_test
gpu_count=4
run_num=2
device=$((gpu_count - 1 - (run_num % gpu_count)))
echo "run_num: $run_num, device: $device"
python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &

yaml_config=../config/HCMTL.yaml
script=hmtl.py
config=merged_sf_hmtl_pe_test
gpu_count=4
run_num=3
device=$((gpu_count - 1 - (run_num % gpu_count)))
echo "run_num: $run_num, device: $device"
python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &



yaml_config=../config/HCMTL.yaml
script=hmtl_cmb.py
config=merged_sf_hmtl_cmb_test
gpu_count=4
run_num=0
device=$((run_num % gpu_count))
echo "run_num: $run_num, device: $device"
python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &

yaml_config=../config/HCMTL.yaml
script=hmtl_cmb.py
config=merged_sf_hcmtl_test
gpu_count=4
run_num=1
device=$((run_num % gpu_count))
echo "run_num: $run_num, device: $device"
python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &