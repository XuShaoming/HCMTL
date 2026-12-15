python3 stl_smtl_inf.py --config merged_sf_stl_iif --device=0 --yaml_config=../config/HCMTL.yaml &
python3 stl_smtl_inf.py --config merged_sf_smtl_iif --device=1 --yaml_config=../config/HCMTL.yaml &
python3 hmtl_inf.py --config merged_sf_hmtl_iif --device=0 --yaml_config=../config/HCMTL.yaml &
python3 hmtl_inf.py --config merged_sf_hmtl_pe_iif --device=1 --yaml_config=../config/HCMTL.yaml &
python3 hmtl_cmb_inf.py --config merged_sf_hmtl_cmb_scif --device=3 --yaml_config=../config/HCMTL.yaml &
python3 hmtl_cmb_inf.py --config merged_sf_hcmtl_scif --device=2 --yaml_config=../config/HCMTL.yaml &