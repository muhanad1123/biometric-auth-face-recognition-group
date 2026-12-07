import cv2
import face_recognition

# متغيرات لتخزين بصمة الوجه المسجل واسمه
enrolled_face = None
student_name = "Student_1"

# تشغيل الكاميرا الأساسية
camera = cv2.VideoCapture(0)

print("=== نظام المصادقة بالتعرف على الوجه ===")
print("اضغط [s] لتسجيل الوجه (Enroll)")
print("اضغط [r] لمسح الوجه المسجل")
print("اضغط [q] للخروج")

while True:
    ret, frame = camera.read()
    if not ret:
        print("تعذر فتح الكاميرا.")
        break

    # تصغير الصورة لتسريع الأداء وتحويل الألوان إلى RGB
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # اكتشاف الوجوه واستخراج البصمة الرقمية (128-D Embedding)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    key = cv2.waitKey(1) & 0xFF

    # 1. التسجيل (Enrollment) عند الضغط على حرف s
    if key == ord('s'):
        if len(face_encodings) == 1:
            enrolled_face = face_encodings[0]
            print(f"[تم] تم تسجيل وجه {student_name} بنجاح!")
        else:
            print("[تنبيه] تأكد من وجود وجه واحد فقط أمام الكاميرا.")

    # مسح التسجيل عند الضغط على حرف r
    elif key == ord('r'):
        enrolled_face = None
        print("[تم] مسح البصمة المسجلة.")

    # الخروج عند الضغط على حرف q
    elif key == ord('q'):
        break

    # 2. التحقق والمطابقة (Verification)
    for (top, right, bottom, left), current_face in zip(face_locations, face_encodings):
        top, right, bottom, left = top * 4, right * 4, bottom * 4, left * 4

        if enrolled_face is None:
            color = (0, 165, 255)  # برتقالي
            label = "Press 'S' to Enroll"
        else:
            # حساب المسافة الإقليدية (Euclidean Distance) للمطابقة
            distance = face_recognition.face_distance([enrolled_face], current_face)[0]
            confidence = round((1 - distance) * 100, 1)

            if distance < 0.50:
                color = (0, 255, 0)  # أخضر - قبول
                label = f"ACCEPT: {student_name} ({confidence}%)"
            else:
                color = (0, 0, 255)  # أحمر - رفض
                label = f"REJECT: Unknown ({confidence}%)"

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Biometric Face Authentication", frame)

camera.release()
cv2.destroyAllWindows()