# OneSVG




# Preparation

## Environment
```bash
conda create -n OneSVG python=3.9.18 -y
conda activate OneSVG
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2
pip install -r requirement.txt

# install torchscale
cd torchscale
pip install -e .
```

## Datasets
The detailed instruction is in [prepare_datasets.md](tools/prepare_datasets.md)

## Pretrained weights
Download the pretrained weights of BEiT-3 to pretrain_weights
```bash
mkdir pretrain_weights && cd pretrain_weights

## Text Tokenizer
wget https://github.com/addf400/files/releases/download/beit3/beit3.spm
## BEiT-3 Base
wget https://github.com/addf400/files/releases/download/beit3/beit3_base_patch16_224.pth
## BEiT-3 Large
wget https://github.com/addf400/files/releases/download/beit3/beit3_large_patch16_224.pth
```


# Quick Start


```
bash run_scripts/train.sh
```

If you want to use multi-gpu training, simply modify the `gpu` in the run_scripts/train.sh. Please notice that you should execute this bash script under the first-level directory (the path with train.py).

To evaluate OneSVG, specify the model file path in test.sh according to your requirements and run the script:

```
bash run_scripts/test.sh
```


## Weights

Our model weights have already been open-sourced and can be directly downloaded from [[Gdrive]](https://drive.google.com/drive/folders/1j2KHVcu7gdOfI91igEV0IhwyPospXHnr?usp=sharing)

# Acknowledgements

The code is based on [SwimVG](https://github.com/liuting20/SwimVG), and [BEiT-3](https://github.com/microsoft/unilm/tree/master/beit3). We thank the authors for their open-sourced code and encourage users to cite their works when applicable.

## :pushpin: Citation
If OneSVG is useful for your research, please consider citing:
```bibtex

```

## :e-mail: Contact
For any question about our paper or code, please contact [Liangtao Shi](mailto:shilt@mail.hfut.edu.cn).
