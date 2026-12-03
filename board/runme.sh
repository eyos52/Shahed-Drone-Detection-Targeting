docker run -it --rm -p 7774:8888 --shm-size=4096m --mount source=$(pwd),target=/home/root,type=bind smu-22.04:latest
