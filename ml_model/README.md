# ml_model/

Place the trained model here:

```
ml_model/
├── resnet_model.h5      <- YOU must add this file (not included in the repository)
└── class_names.json     <- included; maps class name -> output index
```

`resnet_model.h5` is the ResNet50V2 model trained in the project notebook
(`ML_project.ipynb`). Verify the installation with:

```
python manage.py check_model
```
