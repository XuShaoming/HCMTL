yaml_config=../config/HCMTL.yaml
script=stl.py
config=merged_sf_stl
gpu_count=4
for run_num in 0 1 2 3 4 5
do 
    device=$((gpu_count - 1 - (run_num % gpu_count)))
    echo "run_num: $run_num, device: $device"
    python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &
done

yaml_config=../config/HCMTL.yaml
script=smtl.py
config=merged_sf_smtl
gpu_count=4
for run_num in 0 1 2 3 4 5
do 
    device=$((run_num % gpu_count))
    echo "run_num: $run_num, device: $device"
    python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &
done

yaml_config=../config/HCMTL.yaml
script=hmtl.py
config=merged_sf_hmtl
gpu_count=4
for run_num in 0 1 2 3 4 5
do 
    device=$((gpu_count - 1 - (run_num % gpu_count)))
    echo "run_num: $run_num, device: $device"
    python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &
done

yaml_config=../config/HCMTL.yaml
script=hmtl_cmb.py
config=merged_sf_hmtl_cmb
gpu_count=4
for run_num in 0 1 2 3 4 5
do 
    device=$((run_num % gpu_count))
    echo "run_num: $run_num, device: $device"
    python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &
done


yaml_config=../config/HCMTL.yaml
script=hmtl.py
config=merged_sf_hmtl_pe
gpu_count=4
for run_num in 0 1 2 3 4 5
do 
    device=$((gpu_count - 1 - (run_num % gpu_count)))
    echo "run_num: $run_num, device: $device"
    python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &
done

yaml_config=../config/HCMTL.yaml
script=hmtl_cmb.py
config=merged_sf_hcmtl
gpu_count=4
for run_num in 0 1 2 3 4 5
do 
    device=$((run_num % gpu_count))
    echo "run_num: $run_num, device: $device"
    python3 $script --run_num=$run_num --yaml_config=$yaml_config --config=$config --device=$device &
done