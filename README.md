# 🐶🐱 Cat vs Dog Image Classifier

This project implements a Convolutional Neural Network (CNN) to classify images as cats or dogs. The model is trained using TensorFlow/Keras and deployed using Streamlit for real-time predictions.

---

## 🚀 Features

* Image classification using CNN
* Data preprocessing and augmentation
* Interactive Streamlit web application
* Real-time predictions with confidence score

---

## 🛠️ Tech Stack

* Python
* TensorFlow / Keras
* Streamlit
* NumPy, PIL

---

## 📊 Model Performance

* Achieved up to **~85–90% validation accuracy**
* Performance may vary depending on dataset and training configuration

---

## 📁 Project Structure

```
cat_dog_classifier/
│── train.py                # Model training script
│── app.py                  # Streamlit application
│── screenshots/            # Output screenshots
│   ├── cat_prediction.png
│   ├── dog_prediction.png
│   ├── interface.png
```

---

## 📦 Dataset

* Dataset used: **Cats vs Dogs Dataset (Kaggle)**
* Due to file size limitations, the dataset is not included in this repository

👉 You can download it from:
https://www.kaggle.com/c/dogs-vs-cats/data

---

## 🧠 Trained Model

* The trained model file is not included due to size constraints
* You can generate the model by running the training script

---

## ▶️ How to Run

### 1. Install dependencies

```
pip install tensorflow streamlit numpy pillow
```

### 2. Train the model

```
python train.py
```

### 3. Run the application

```
streamlit run app.py
```

---

## 📸 Results

Sample predictions and UI screenshots are available in the `screenshots/` folder.

---

## 📌 Future Improvements

* Improve accuracy using transfer learning (MobileNet/VGG)
* Optimize model performance with larger datasets
* Deploy application on cloud platforms (Streamlit Cloud)

---

## 👩‍💻 Author

Benita Benny
