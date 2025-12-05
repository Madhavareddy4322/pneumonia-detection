# Pneumonia Detection

## Setup
1. Create a virtual env and install:
   pip install -r requirements.txt

2. Ensure dataset prepared at:
   data/prepared/train/NORMAL, data/prepared/train/PNEUMONIA, same for val/test.

## Training
Run python src/train.py with appropriate arguments.
The best model will be saved in models/checkpoints/best.pth and models/final/model_best.pth.


## Evaluate
Run python src/evaluate.py to evaluate the model.
Results (e.g., figures) will be saved in figures.

## Inference
Run python src/infer.py to make predictions on new images.
