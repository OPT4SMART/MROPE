ARG UBUNTU_VERSION=20.04
ARG WEBOTS_VERSION=R2022a

FROM cyberbotics/webots:${WEBOTS_VERSION}-ubuntu${UBUNTU_VERSION}

ENV DEV_NAME=opt4smart
ENV ROS_DISTRO=foxy
ENV WS_NAME=crazychoir_ws

##########################################################
# Solves bugs of cyberboics/webots:R2022a image
RUN rm /etc/apt/sources.list.d/cuda.list
RUN apt-key del 7fa2af80
RUN apt-get update && apt-get install -y --no-install-recommends wget
RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/cuda-keyring_1.0-1_all.deb
RUN dpkg -i cuda-keyring_1.0-1_all.deb
##########################################################

RUN apt-get update -q && \
    apt-get upgrade -yq && \
    apt-get install -yq \
        apt-transport-https \
        apt-utils \
        bash-completion \
        build-essential \
        cmake \
        curl \
        git \
        gedit \
        locales \
        lsb-release \
        nano \
        make gcc-arm-none-eabi \
        openssh-client \
        python3-argcomplete \
        python3-pip \
        software-properties-common \
        sudo \
        swig \
        vim \
        wget \
        xterm \
    && rm -rf /var/lib/apt/lists/*


# Install ROS 2 
RUN locale-gen en_US en_US.UTF-8 
RUN update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 
RUN export LANG=en_US.UTF-8

RUN add-apt-repository universe
    
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
RUN echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | tee /etc/apt/sources.list.d/ros2.list > /dev/null

RUN apt update -qq && \
    apt install -yq --no-install-recommends\
        ros-${ROS_DISTRO}-desktop \
        ros-${ROS_DISTRO}-vision-msgs \
        ros-${ROS_DISTRO}-hardware-interface \
        ros-${ROS_DISTRO}-controller-manager \
        ros-${ROS_DISTRO}-rqt-graph \
        ros-${ROS_DISTRO}-gazebo-* \
        ros-${ROS_DISTRO}-dynamixel-sdk \
        ros-${ROS_DISTRO}-rviz2 \
        ros-${ROS_DISTRO}-turtlebot3-msgs \
        ros-${ROS_DISTRO}-turtlebot3 \
        python3-rosdep \
        python3-colcon-common-extensions \
        ros-dev-tools \
        python3-argcomplete \
        python3-vcstool 

RUN pip3 install -U pip setuptools==58.2.0

RUN groupadd -g 1000 ${DEV_NAME} && \
     useradd -d /home/${DEV_NAME} -s /bin/bash -m ${DEV_NAME} -u 1000 -g 1000 && \
     usermod -aG sudo ${DEV_NAME} && \
     echo '%sudo ALL=(ALL) NOPASSWD:ALL' >> /etc/sudoers

# Install CrazyChoir
RUN mkdir -p /home/${DEV_NAME}/${WS_NAME}
COPY ./requirements.txt /home/${DEV_NAME}/${WS_NAME}/

WORKDIR /home/${DEV_NAME}/${WS_NAME}
RUN pip3 install --upgrade pip && \
    pip3 install -r requirements.txt && \
    pip3 install --no-deps disropt
    # pip3 install setuptools==58.2.0


# Clone Crazyflie firmware
USER root
WORKDIR /home/${DEV_NAME}/
RUN git clone --recursive https://github.com/bitcraze/crazyflie-firmware.git
WORKDIR /home/${DEV_NAME}/crazyflie-firmware/
RUN git submodule init && git submodule update

# Build the bindings
RUN make cf2_defconfig 
RUN make -j 12 
RUN make bindings_python 

##########################################################
# Solves bugs related to PyQt5
# RUN pip uninstall -y PyQt5
# RUN pip install --force-reinstall --no-deps PyQt5
##########################################################

# ##########################################################
# # Solves proxy issues
# USER root
# ENV HTTP_PROXY=http://192.168.1.254:3128
# ENV HTTPS_PROXY=$HTTP_PROXY
# RUN echo 'Acquire::http::Proxy "http://192.168.1.254:3128/";' >> /etc/apt/apt.conf
###########################################################

RUN apt update -qq && \
    apt install -yq ros-${ROS_DISTRO}-plotjuggler-ros \
                    ros-${ROS_DISTRO}-rmw-cyclonedds-cpp 
 

# Install ros2-vicon-receiver 
USER root
WORKDIR /home/${DEV_NAME}/
RUN git clone https://github.com/OPT4SMART/ros2-vicon-receiver.git && \
    cd /home/${DEV_NAME}/ros2-vicon-receiver/ && \
    ./install_libs.sh 
RUN sudo rm -rf /home/${DEV_NAME}/ros2-vicon-receiver             

##########################################################
# Install python tools
RUN pip install tqdm tikzplotlib cvxpy networkx

RUN usermod -a -G plugdev ${DEV_NAME}

USER ${DEV_NAME}


##########################################################
# Install qpSWIFT
WORKDIR /home/${DEV_NAME}/
RUN git clone https://github.com/qpSWIFT/qpSWIFT && \
    cd /home/${DEV_NAME}/qpSWIFT/python && \
    sudo python3 setup.py install 
RUN sudo rm -rf /home/${DEV_NAME}/qpSWIFT
##########################################################

WORKDIR /home/${DEV_NAME}/${WS_NAME}


# Set useful .bashrc aliases
RUN echo 'PROMPT_DIRTRIM=1' >> /home/${DEV_NAME}/.bashrc
RUN echo 'export ROS_DOMAIN_ID=100' >> /home/${DEV_NAME}/.bashrc
RUN echo 'source /opt/ros/foxy/setup.bash' >> /home/${DEV_NAME}/.bashrc
RUN echo 'alias ros2-init="source /opt/ros/foxy/setup.bash"' >> /home/${DEV_NAME}/.bashrc
RUN echo 'alias ros2-build="colcon build --symlink-install"' >> /home/${DEV_NAME}/.bashrc
RUN echo 'alias ros2-source="source install/setup.bash"' >> /home/${DEV_NAME}/.bashrc
RUN echo 'alias ros2-clean="rm -rf build/ log/ install/"' >> /home/${DEV_NAME}/.bashrc
RUN echo 'export TURTLEBOT3_MODEL=burger' >> /home/${DEV_NAME}/.bashrc
RUN echo 'export GAZEBO_MODEL_PATH="${GAZEBO_MODEL_PATH}:/home/${DEV_NAME}/turtlebot3_ws/src/turtlebot3_simulations/turtlebot3_gazebo/models"' >> /home/${DEV_NAME}/.bashrc
