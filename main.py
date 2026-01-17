import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Dữ liệu mẫu (Data):
# X là số giờ học (đầu vào)
X = np.array([[1], [2], [3], [4], [5]]) 
# y là điểm số tương ứng (đầu ra - Label)
y = np.array([1.5, 3.0, 4.5, 6.0, 7.5]) 

# 2. Tạo và huấn luyện mô hình (Training):
# Máy sẽ tự tìm ra công thức liên hệ giữa Giờ học và Điểm số
model = LinearRegression()
model.fit(X, y)

# 3. Thử tài dự đoán:
# Hỏi máy: "Nếu tôi học 10 tiếng thì được mấy điểm?"
hours_to_predict = np.array([[10]])
prediction = model.predict(hours_to_predict)

# 4. In kết quả ra màn hình:
print(f"---------------------------------------")
print(f"Neu ban hoc 10 gio, may du doan ban duoc: {prediction[0]:.2f} diem")
print(f"---------------------------------------")