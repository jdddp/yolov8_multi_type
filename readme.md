## YOLOV8跨设备记录
### 1 前言
**工程目的**
- 记录模型**转换**方式
- **统一接口**：不同类型模型
- 便于评估不同类型性能差异

**三种类型**
- pt（不参与讨论，不存在边缘段部署可能）
- onnx
- rknn

### 2 过程记录
#### 2.1 pt转onnx
~~~bash
#要改一下网络结构提前截断，这边照着下文链接中的改好了（ultralytics/nn/modules/head.py和ultralytics/engine/exporter.py），可以直接用./ultralytics-rk3399
cd ./ultralytics-rk3399
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -e .
python export_onnx_2rk.py
~~~
#### 2.2 onnx转rknn：涉及到apt安装，找了个pytorch-runtime的官方镜像，在容器内操作比较稳妥
~~~bash
conda create -n rknn python=3.9 #注意：保持和边缘侧python3版本一致，多一事不如少一事
apt-get install libxslt1-dev zlib1g-dev libglib2.0 libsm6 libgl1-mesa-glx libprotobuf-dev gcc git
conda activate rknn
cd ./tool_rk/rknn-toolkit2-master/rknn-toolkit2
pip instal
l -r packages/x86_64/requirements_cp39-2.3.0.txt  -i https://mirrors.aliyun.com/pypi/simple
pip install packages/x86_64/rknn_toolkit2-2.3.0-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
pip install onnx==1.14.1 protobuf==3.20.3 -i https://mirrors.aliyun.com/pypi/simple

python ./tools/onnx2rknn/yolo_rknn.py
~~~

#### 2.3 onnx推理
onnx需用未改动代码导出一份onnx模型
~~~bash
cd ./libs
python yolov8onnx.py
~~~
#### 2.4 结果一致性校验
- 原始图像：./tets/src_imgs
- pt官方推理: ./tets/pt_infer
- onnx推理: ./tets/onnx_infer
- rknn推理: ./tets/rknn_infer



### 3.0 3588基本操作
- **依赖文件获取至3588目标位置：**/usr/lib/librknnrt.so 
    - 获取方式： https://github.com/airockchip/rknn-toolkit2/blob/master/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so
    - *大小约为7M， wget下载概率损坏*
    - ./tools/librknnrt.so

### 参考内容
- https://blog.csdn.net/GREEN_cq/article/details/141607095
- https://blog.csdn.net/A_l_b_ert/article/details/140822319
- https://blog.csdn.net/GREEN_cq/article/details/141607095
- ./ultralytics-rk3399/tool_rk/rknn-toolkit2-master/doc






