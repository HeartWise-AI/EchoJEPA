# EchoPrime: A Multi-Video View-Informed Vision-Language Model for Comprehensive Echocardiography Interpretation

This repository contains the official inference code for the following paper:

**EchoPrime: A Multi-Video View-Informed Vision-Language Model for Comprehensive Echocardiography Interpretation**  
*Milos Vukadinovic, Xiu Tang, Neal Yuan, Paul Cheng, Debiao Li, Susan Cheng, Bryan He\*, David Ouyang\**  
[Read the paper on arXiv](https://arxiv.org/abs/2410.09704), 
[See the demo](https://x.com/i/status/1846321746900558097)

![EchoPrime Demo](assets/demo_image.png)

## How To Use
1) Clone the repository and navigate to the EchoPrime directory `git clone https://github.com/echonet/EchoPrime`
2) Download model data 
    * `wget https://github.com/echonet/EchoPrime/releases/download/v1.0.0/model_data.zip`
    * `wget https://github.com/echonet/EchoPrime/releases/download/v1.0.0/candidate_embeddings_p1.pt`
    * `wget https://github.com/echonet/EchoPrime/releases/download/v1.0.0/candidate_embeddings_p2.pt`
    * Check the downloads against the v1.0.0 checksums before unpacking them, and stop if any line does not say `OK`:
```
sha256sum -c <<'EOF'
b29362b6b40e8695b138d191f874ad92417b6da9fcdb2f0764ed1440be5272b3  model_data.zip
72040020deb8503bffe434d0cb9ce013d36b9265789072c1f61877dd97cbaae7  candidate_embeddings_p1.pt
9a4ef1b9e1d0b64c8a922b504ecf0afb335658b1265aa28d5c9c52944e1ce282  candidate_embeddings_p2.pt
EOF
```
    * `unzip model_data.zip`
    *  `mv candidate_embeddings_p1.pt model_data/candidates_data/`
    *  `mv candidate_embeddings_p2.pt model_data/candidates_data/`
3) Install requirements `pip install -r requirements.txt`
4) Test on a sample input. 50 - number of videos, 3 number of channels, 16 - number of frames, 224 - height and width 
```
from echo_prime import EchoPrime
import torch
ep = EchoPrime()
ep.predict_metrics(ep.encode_study(torch.zeros((50, 3, 16, 224, 224))))
```
5) Follow EchoPrimeDemo.ipynb notebook to see how to correctly process the input and inference Echoprime.

## Licence
This project is licensed under the terms of the MIT license.


## FAQ:
### How to load pretrained video encoder and text encoder for fune-tuning?
`load_for_finetuning.py` script shows how to load pretrained EchoPrime video and text encoder.

### After processing the images they appear green-tinted.
Make sure that you have the correct libraries installed. Use requirements.txt to install the dependencies.

### How to run the code in docker?

```
docker build -t echo-prime .
```

```
docker run -d --name echoprime-container --gpus all echo-prime tail -f /dev/null
```
Then you can attach to this container and run the notebook located at 
`/workspace/EchoPrime/EchoPrimeDemo.ipynb`.

### Can I generate the report in my language?

This project has been developed for the English language.

Users can add their language, the list of supported languages is:
- English (`en`)
- Italian (`it`)

To generate the reports in your language just use one of the country codes above when creating the EchoPrime Object `ep = EchoPrime(lang="it")`

Other languages may be added, if you are interested, do the following:
1) translating the file [all phrases](/assets/all_phr.json) and create a new file - do not translate the section names, only the phrases
2) Reference the file in `initialize_language()` from [utils.py](/utils/utils.py)
3) Add translation for the sections in `translate_sections()` in [model.py](/echo_prime/model.py)
4) Share your work creating a pull request
