# Cat vs Dog Classifier

A binary image classifier that distinguishes between cats and dogs using transfer learning with VGG16.

## Overview

This project fine-tunes a pre-trained VGG16 model on a dataset of cat and dog images. The top layers of VGG16 are replaced with custom dense layers, and only the last 4 layers are trained while the rest remain frozen.

## Dataset

| Split      | Images | Classes       |
|------------|--------|---------------|
| Training   | 8,005  | cats, dogs    |
| Validation | 2,023  | cats, dogs    |

Expected directory structure:

```
TrainingData/
├── training_set/
│   └── training_set/
│       ├── cats/
│       └── dogs/
└── test_set/
    └── test_set/
        ├── cats/
        └── dogs/
```

## Model Architecture

- **Base model**: VGG16 (ImageNet weights, all layers frozen except the last 4)
- **Custom head**:
  - `Flatten`
  - `Dense(128, relu)`
  - `Dense(128, relu)`
  - `Dense(2, softmax)` — output layer (cat / dog)

## Training Configuration

| Parameter         | Value                    |
|-------------------|--------------------------|
| Input size        | 224 × 224 × 3            |
| Batch size        | 16                       |
| Optimizer         | Adam                     |
| Loss              | Categorical Crossentropy |
| Max epochs        | 5                        |
| Early stopping    | patience=3 (val_loss)    |

### Data Augmentation (training only)

- Rescale: 1/255
- Rotation range: 20°
- Width / height shift: 0.2
- Horizontal flip: enabled

## Results

Achieved ~**92% validation accuracy** after training.

## Dependencies

| Package     | Version |
|-------------|---------|
| TensorFlow  | 2.21.0  |
| Keras       | 3.13.2  |
| NumPy       | 2.4.3   |
| Pillow      | 12.1.1  |
| SciPy       | 1.17.1  |

Install dependencies:

```bash
pip install tensorflow keras numpy pillow scipy
```

## Usage

Open `Cat_vs_Dog.ipynb` and run all cells in order:

1. **Cell 1** — Import libraries and verify versions
2. **Cell 2** — Configure data paths and create data generators
3. **Cell 3** — Build and train the model
4. **Cell 4** — Run inference on a single image

### Inference example

```python
result = Cat_dog(r"C:\path\to\your\image.jpg")
print(result)  # "Cat" or "Dog"
```
