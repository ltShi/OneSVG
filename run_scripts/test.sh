dataset_name="refcocog_g" # "refcoco", "refcoco+", "refcocog_g", "refcocog_u"
config_name="base_320.yaml" # "large_320.yaml"
gpu=1
split_name="val" # "val", "testA", "testB" 

model_dir="./models/refcocog_g.pth"

# Evaluation on the specified of the specified dataset
filename=$dataset_name"_$(date +%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES=$gpu \
python \
-u test.py \
--config config/$dataset_name/$config_name \
--opts TEST.test_split $split_name TEST.model_dir $model_dir TEST.batch_size 32\

