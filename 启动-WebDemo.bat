@echo off
chcp 65001 >nul
set PY=D:\000data\002amdyData\000gitData\gnm-env\python312\python.exe
set ROOT=C:\002data\002gitdata\gnm

echo [1/3] 启动摄像头实时 Demo（HTTPS + 局域网监听 0.0.0.0:8771）
start "gnm-webcam-8771" /min "%PY%" "%ROOT%\webcam_demo\server.py"

echo [2/3] 启动官方交互页静态服务 http://127.0.0.1:8772
start "gnm-docs-8772" /min "%PY%" -m http.server 8772 --bind 127.0.0.1 --directory "%ROOT%\docs"

echo [3/3] 等待模型加载后打开本机页面
timeout /t 8 /nobreak >nul
start "" https://127.0.0.1:8771/

echo.
echo  本机（HTTPS） : https://127.0.0.1:8771/     ← 首次会提示证书不受信任，点「高级/继续前往」即可
echo  局域网设备   : https://192.168.0.123:8771/  （另一台电脑用这个；同 Wi-Fi 或 Tailscale 均可）
echo  Tailscale    : https://100.66.22.72:8771/
echo  官方 Head 页 : http://127.0.0.1:8772/head/index.html#sec5
echo  官方 Body 页 : http://127.0.0.1:8772/body/index.html#sec4
echo.
echo 说明：局域网访问必须走 https，因为浏览器只在「安全上下文」里才允许调用摄像头；
echo       明文 http 只能看页面/用内置样例，点开启摄像头会被浏览器拦掉。
echo 停止服务：关掉标题为 gnm-webcam-8771 / gnm-docs-8772 的最小化窗口。
pause
