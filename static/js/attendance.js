document.addEventListener('DOMContentLoaded', () => {
  const video = document.getElementById('video');
  const resultDiv = document.getElementById('result');
  let processing = false;

  // Mở webcam
  navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => {
      video.srcObject = stream;
    })
    .catch(err => {
      alert("Không thể truy cập webcam: " + err);
    });

  // Hàm chụp ảnh webcam và gửi đi nhận diện
  function captureAndRecognize() {
    if (processing) return; // tránh chạy song song
    processing = true;

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    canvas.getContext('2d').drawImage(video, 0, 0);

    canvas.toBlob(blob => {
      const formData = new FormData();
      formData.append('face_image', new File([blob], 'face.jpg', { type: 'image/jpeg' }));

      fetch('/recognize_face', {
        method: 'POST',
        body: formData
      }).then(res => res.json())
        .then(data => {
          if (data.status === 'success') {
            resultDiv.style.color = '#28a745';
            resultDiv.innerText = data.message;

            // Dừng webcam stream
            if (video.srcObject) {
              video.srcObject.getTracks().forEach(track => track.stop());
            }

            // Chuyển về trang index sau 3 giây
            setTimeout(() => {
              window.location.href = "/";
            }, 3000);

          } else {
            resultDiv.style.color = '#dc3545';
            resultDiv.innerText = data.message || "Không nhận diện được!";
            processing = false; // cho phép tiếp tục nhận diện
          }
        })
        .catch(err => {
          resultDiv.style.color = '#dc3545';
          resultDiv.innerText = "Lỗi trong quá trình nhận diện!";
          console.error(err);
          processing = false;
        });
    }, 'image/jpeg', 0.9);
  }

  // Chụp và nhận diện cứ mỗi 1 giây
  setInterval(captureAndRecognize, 1000);
});
