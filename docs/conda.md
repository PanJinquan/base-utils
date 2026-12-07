# 

```bash
# 配置清华镜像源
# 添加清华的 conda-forge 镜像通道
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
# 添加清华的 main 和 free 镜像通道
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
# 设置搜索时显示通道地址，方便确认
conda config --set show_channel_urls yes


# 安装cuda-toolkit
conda install -c conda-forge cuda-toolkit=13.0
```