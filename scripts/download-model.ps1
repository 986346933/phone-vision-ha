$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path 'models' | Out-Null
$url = 'https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8n-pose.onnx'
$out = 'models\yolov8n-pose.onnx'
Write-Host "Downloading yolov8n-pose.onnx (~12.9 MB)..."
curl.exe -fL -o $out $url
$item = Get-Item $out
Write-Host ("Done: {0} ({1:N2} MB)" -f $item.FullName, ($item.Length / 1MB))
