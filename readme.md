## YOLOV8跨设备记录
####

### 1 前言
**工程目的**
- 记录模型**转换**方式
- **统一接口**：不同类型模型
- 便于评估不同类型性能差异

pc端操作环境
- **33** 服务器
- **镜像：** pytorch212cu118-multi-gpu-jzp:latest

**三种类型**
- pt（不参与讨论，不存在边缘段部署可能）
- onnx
- rknn

### 2 过程记录
#### 2.0 3588基本操作
- **依赖文件获取至3588目标位置：**/usr/lib/librknnrt.so 
    - 获取方式： https://github.com/airockchip/rknn-toolkit2/blob/master/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so
    - *大小约为7M， wget下载概率损坏*
    - ./tools/librknnrt.so

#### 2.1 pt->onnx->rknn过程记录
 https://blog.csdn.net/GREEN_cq/article/details/141607095
pt开始
- pt->onnx
    - 需修改代码包部分内容，参照上链接
    - 101服务器，**containerId:** 2635f8c33040
        - /suanfa-1/jzp/0002_dataset/0000_blade/EX_OB/ultralytics-rk3399/export_onnx_2rk.py
- onnx->rknn
    - 需安装rknn_toolkit2，参考如下
    - 可前往101服务器
        - **containerId:** 2635f8c33040
        - conda activate rk3399
        - /suanfa-1/jzp/0002_dataset/0000_blade/EX_OB/ultralytics-rk3399/tool_rk/yolov8n_onnx_tensorRT_rknn_horizon_dfl-main/yolov8_rknn
    - 环境参考：https://blog.csdn.net/A_l_b_ert/article/details/140822319
    - 导出参考：https://blog.csdn.net/GREEN_cq/article/details/141607095
        - ./tools/onnx2rknn
    - yolov8rknn类
        - ./libs/yolov8rknn.py



