import zipfile
import io
import requests

# Link tải source code dạng zip của nhánh master
url = "https://github.com/hudl/open-data/archive/refs/heads/master.zip"
print("Đang tải kho dữ liệu từ GitHub...")
response = requests.get(url)

if response.status_code == 200:
    z = zipfile.ZipFile(io.BytesIO(response.content))
    z.extractall("dataset/raw/")
    print("Đã tải và giải nén thành công toàn bộ dữ liệu thô vào thư mục dataset/raw/!")