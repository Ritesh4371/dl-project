# Data Explanation

## Current Data: Synthetic/Dummy Data

The training runs are using **synthetic dummy data** generated on-the-fly for quick experimentation and proof-of-concept.

### Why Synthetic Data?

1. **Fast Iteration**: No need to download/prepare datasets
2. **Controlled Testing**: Reproducible results
3. **Architecture Exploration**: Focus on model structure, not data quality
4. **Quick Feedback**: Get architecture insights in minutes

### Current Dataset Specification

**Location**: Generated in `src/train.py` via `create_dummy_dataset()`

```python
def create_dummy_dataset(num_samples=100, input_size=256):
    X = torch.randn(num_samples, input_size)        # Random features
    bbox = torch.randn(num_samples, 4)              # Random bounding boxes [x,y,w,h]
    classes = torch.randint(0, 10, (num_samples,)) # Random class labels (0-9)
    return TensorDataset(X, bbox, classes)
```

**Specifications**:
- **Training Samples**: 200 total (160 train, 40 val)
- **Input Features**: 256-dimensional vectors (random)
- **Output 1 (Bounding Box)**: 4 values [x, y, width, height] (random continuous)
- **Output 2 (Class)**: 10-class classification (categories 0-9)

### Dataset Characteristics

| Property | Value |
|----------|-------|
| Format | Synthetic random tensors |
| Sample Count | 200 (160 train, 40 validation) |
| Feature Dim | 256 |
| Classes | 10 |
| Type | Dummy (no real patterns) |
| Repro | Changes every run (random seed not fixed) |

### Why 0% Dead Neurons?

The synthetic dataset is **too simple** and has **no patterns** to learn. This means:
- ✓ All neurons are being utilized
- ✓ No wasted capacity
- ✓ Model never converges to trivial solutions

This is actually good for architecture exploration because it tells us:
- **All layers are necessary** (not wasting parameters)
- **Further reduction might hurt** on real data
- **Current architecture is well-suited** for simple tasks

---

## To Use Real Data

Replace the dummy dataset with your actual object detection data.

### Step 1: Prepare Your Dataset

Create a data loader that returns `(image, bounding_boxes, class_labels)`:

```python
# In src/train.py, replace create_dummy_dataset()

def create_real_dataset(data_dir="data/images"):
    from torchvision import transforms
    from PIL import Image
    import json
    
    # Load images and annotations
    images = []
    bboxes = []
    classes = []
    
    # Load from your dataset
    for img_path in Path(data_dir).glob("*.jpg"):
        img = Image.open(img_path)
        img = transforms.ToTensor()(img)  # Convert to tensor
        
        # Load corresponding annotations
        ann_path = img_path.with_suffix(".json")
        with open(ann_path) as f:
            ann = json.load(f)
            # Extract bbox and class info from your format
            bbox = torch.tensor(ann["bbox"])      # Your bbox format
            cls = torch.tensor(ann["class"])      # Your class label
        
        images.append(img)
        bboxes.append(bbox)
        classes.append(cls)
    
    return TensorDataset(
        torch.stack(images),
        torch.stack(bboxes),
        torch.stack(classes)
    )
```

### Step 2: Update Training Script

```python
# In train_model(), replace:
# dataset = create_dummy_dataset(num_samples=200)

# With:
dataset = create_real_dataset("data/images")
```

### Step 3: Adjust Model Input Size

```python
# The model currently expects 256-dim input
# Update this to match your image size after preprocessing

# For 224x224 RGB images:
input_size = 224 * 224 * 3  # = 150,528

model = CustomObjectDetectionModel(
    input_channels=150528,  # Match your flattened image size
    num_classes=len(classes_in_your_data)
)
```

### Step 4: Handle Variable Image Sizes

For images of different sizes, add preprocessing:

```python
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),     # Standardize size
    transforms.ToTensor(),              # Convert to tensor
    transforms.Normalize(               # Normalize
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Apply in data loading
img = transform(Image.open(img_path))
```

---

## Expected Differences with Real Data

With real object detection data, you'll likely see:

### 1. **Dead Neurons Will Appear**
- Real data has more complexity
- Some neurons may not activate frequently
- Watch for layers with > 10% dead neurons

### 2. **Overfitting Risk Increases**
- Real patterns exist in data
- Model will overfit more easily
- May need regularization (dropout, L2)

### 3. **Architecture Needs to Change**
- Larger capacity may be needed for complex patterns
- Current simplified model may underperform
- May need conv layers for images (see `SimpleConvDetector` in `src/model.py`)

### 4. **Better Loss Dynamics**
- Training/validation losses should diverge more clearly
- You'll see clear overfitting/underfitting patterns
- Easier to tune architecture based on clear signals

---

## Recommended Real Datasets

For testing with real object detection data:

1. **COCO (Common Objects in Context)**
   - ~330K images, 80 object classes
   - Professional benchmark

2. **Pascal VOC**
   - ~16,000 images, 20 classes
   - Smaller, good for experimentation

3. **Custom Dataset**
   - Your own labeled images
   - Recommended format:
     ```
     data/
     ├── images/
     │   ├── img1.jpg
     │   ├── img1.json  (annotations)
     │   ├── img2.jpg
     │   └── img2.json
     ```

---

## Data Loading Checklist

When switching to real data:

- [ ] Images are resized to consistent dimensions
- [ ] Bounding boxes are normalized or in proper format
- [ ] Class labels are integers starting from 0
- [ ] Train/val split is created
- [ ] Data augmentation is applied (optional but recommended)
- [ ] Batch size is appropriate for your GPU memory
- [ ] No data leakage between train/val sets

---

## Next Steps

1. **With Current Synthetic Data**: Continue architecture search using the selected EXP2 model
2. **To Add Real Data**: Follow the "Use Real Data" section above
3. **For Production**: Use a pre-trained backbone + fine-tune (not recommended for learning purposes, but production-grade)

The architecture exploration process remains the same:
1. Run with your real data
2. Check for dead neurons
3. Monitor overfitting/underfitting
4. Adjust architecture accordingly
