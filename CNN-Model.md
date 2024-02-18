이미지 파일을 input으로 하여 circle, rectangle, triangle 세 클래스 중 하나로 예측하는 CNN Model 
* Input : iPad-drawn digital image
* Output : Predicted value (circle, rectangle, triangle) 

# 1. Digital Image Test Model
## 1.1. Dataset - train & test 
![image](https://github.com/2024-Adoor/Re_less/assets/137870180/a47ccfeb-db63-441e-b2e7-00ba19e59daa)
![image](https://github.com/2024-Adoor/Re_less/assets/137870180/fc05adc1-06de-439f-9924-c33be59c1045)
![image](https://github.com/2024-Adoor/Re_less/assets/137870180/375702c6-3288-4488-8b8d-87211afbb130)

## 1.2. Data for Predict 
![image](https://github.com/2024-Adoor/Re_less/assets/137870180/7b85dbbd-b35e-4f81-b291-4998b3f59e95)

- Dataset과 동일한 조건(그리는 사람, 브러쉬 종류 및 크기 등)
- Dataset과 브러쉬 크기가 다른 조건
- Dataset과 그린 사람이 다른 조건

## 1.3. Python Code (Google Co-Lab)
```import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from keras.preprocessing.image import ImageDataGenerator

# 랜덤시드 고정시키기
np.random.seed(3)

from google.colab import drive
drive.mount('/content/drive')

train_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
        '/content/drive/MyDrive/adoor/NewDataset/train',
        target_size=(500, 500),
        batch_size=3,
        class_mode='categorical')

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
        '/content/drive/MyDrive/adoor/NewDataset/test',
        target_size=(500, 500),
        batch_size=3,
        class_mode='categorical')

# 신경망 모델 구성
model = Sequential()
model.add(Conv2D(32, kernel_size=(3, 3),
                 activation='relu',
                 input_shape=(500, 500, 3)))  # 입력 이미지의 크기를 500x500x3으로 변경
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128, (3, 3), activation='relu'))  # 추가된 Conv2D 레이어
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(3, activation='softmax'))

# 모델 학습 과정
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# 모델 훈련
model.fit(
    train_generator,
    steps_per_epoch=15,
    epochs=50,
    validation_data=test_generator,
    validation_steps=5

# 모델 평가
print("-- Evaluate --")
scores = model.evaluate(test_generator, steps=5)
print("%s: %.2f%%" % (model.metrics_names[1], scores[1] * 100))

# 모델 사용
print("-- Predict --")
output = model.predict_generator(test_generator, steps=5)
np.set_printoptions(formatter={'float': lambda x: "{0:0.3f}".format(x)})
print(test_generator.class_indices)
print(output)

# 테스트 데이터셋에 대한 예측 수행
predictions = model.predict(test_generator)

# 예측 결과 출력
print("-- Predict --")
for i, prediction in enumerate(predictions):
    # 예측 결과를 확률로 표시
    print("Sample", i+1, ":", prediction)
    # 가장 높은 확률을 가진 클래스 인덱스 출력
    predicted_class_index = np.argmax(prediction)
    print("Predicted class index:", predicted_class_index)
    # 예측된 클래스 레이블 출력
    predicted_class_label = list(test_generator.class_indices.keys())[predicted_class_index]
    print("Predicted class label:", predicted_class_label)
```
## 1.4. Predictions for new images
```
from PIL import Image

# 새로운 이미지 경로 배열
new_image_paths = [
    "/content/drive/MyDrive/adoor/NewPredict/Predict001-circle.jpg",
    "/content/drive/MyDrive/adoor/NewPredict/Predict002-rectangle.jpg",
    "/content/drive/MyDrive/adoor/NewPredict/Predict003-triangle.jpg"
    ]

# 이미지 크기 조정 및 전처리
new_image_arrays = []
for image_path in new_image_paths:
    # 이미지 불러오기
    new_image = Image.open(image_path)
    # 이미지 크기 조정
    new_image = new_image.resize((500, 500))
    # 이미지를 배열로 변환하여 정규화
    new_image_array = np.array(new_image) / 255.0
    # 배치 차원을 추가하여 모델에 입력할 수 있는 형태로 변환
    new_image_array = np.expand_dims(new_image_array, axis=0)
    # 리스트에 추가
    new_image_arrays.append(new_image_array)

# 모델에 이미지 입력하여 예측 수행 및 결과 출력
class_names = ["Circle", "Rectangle", "Triangle"]

for i, new_image_array in enumerate(new_image_arrays):
    # 모델에 이미지 입력하여 예측 수행
    predictions = model.predict(new_image_array)
    # 예측 결과 출력
    predicted_class_index = np.argmax(predictions)
    predicted_class = class_names[predicted_class_index]
    confidence = predictions[0][predicted_class_index]

    print("Prediction for", new_image_paths[i])
    print("Predicted Class:", predicted_class)
    print("Confidence:", confidence)
    print()
```
## 1.5 Result 
1. Train Result 
![image](https://github.com/2024-Adoor/Re_less/assets/137870180/47ee340a-6d64-40b4-84d4-de977317dd6a)
![image](https://github.com/2024-Adoor/Re_less/assets/137870180/025d7747-871a-41e3-b5db-595e7c3547f4)

- accuracy: 66.67% 
