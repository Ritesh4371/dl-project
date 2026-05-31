Drop any .jpg / .jpeg / .png images here, then run:

    python inference.py

Annotated predictions (predicted CIFAR-10 class + top-3 confidence) will be
written to ../outputs/ alongside a predictions.json summary.

CIFAR-10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
The model was trained on 32x32 CIFAR-10 images, so unrelated photos may classify
poorly — that's a property of the dataset, not a bug.
