const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const faceImageInput = document.getElementById('face_image');
const registerForm = document.getElementById('register-form');
const resultDiv = document.getElementById('result');

// Mở webcam
navigator.mediaDevices.getUserMedia({ video: true })
.then(stream => {
    video.srcObject = stream;
})
.catch(err => {
    alert('Không thể truy cập webcam: ' + err);
});

// Chụp ảnh từ video
function capturePhoto() {
    const context = canvas.getContext('2d');
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(blob => {
        const file = new File([blob], "face.jpg", {type: "image/jpeg"});
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        faceImageInput.files = dataTransfer.files;
        alert("Đã chụp ảnh mặt, giờ bạn có thể đăng ký.");
    }, 'image/jpeg', 0.9);
}

// Xử lý submit form đăng ký
registerForm.addEventListener('submit', function(e) {
    e.preventDefault();
    const formData = new FormData(registerForm);
    fetch('/register_face', {
        method: 'POST',
        body: formData
    }).then(resp => resp.json())
    .then(data => {
        resultDiv.innerText = data.message;
        if(data.status === 'success'){
            registerForm.reset();
            faceImageInput.value = "";
        }
    }).catch(err => {
        resultDiv.innerText = 'Lỗi: ' + err;
    });
});
