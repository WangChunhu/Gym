import os
import zmq
import msgpack
import subprocess

# 等待 APSIM 回复的最长时间 (毫秒)。APSIM 崩溃时 Python 不会永远卡住。
# 首次启动 dotnet 较慢, 默认给 10 分钟, 可用环境变量 APSIM_RCV_TIMEOUT_MS 修改
RCV_TIMEOUT_MS = int(os.getenv("APSIM_RCV_TIMEOUT_MS", "600000"))
DOTNET = os.getenv("DOTNET", "/usr/bin/dotnet")
APSIM_BUILD = os.getenv("APSIM_BUILD", "Debug")

# Set up a listening server on a random port
def start_apsim(apsim_dir):
    apsim = {}

    # The simulation will connect back to this port:
    context = zmq.Context()
    apsim['context'] = context
    apsim['apsim_socket'] = context.socket(zmq.REP)
    apsim['apsim_socket'].setsockopt(zmq.RCVTIMEO, RCV_TIMEOUT_MS)
    apsim['apsim_socket'].setsockopt(zmq.LINGER, 0)
    # 只监听本机, 不对局域网开放端口
    apsim['apsim_socket'].bind("tcp://127.0.0.1:0")
    apsim['random_port'] = apsim['apsim_socket'].getsockopt(zmq.LAST_ENDPOINT).decode().split(":")[-1]

    apsim['process'] = subprocess.Popen([
        DOTNET,
        f"{apsim_dir}/bin/{APSIM_BUILD}/net8.0/ApsimZMQServer.dll",
        "-p", apsim['random_port'],
        "-P", "interactive",
        "-f", f"{apsim_dir}/Tests/Simulation/ZMQ-Sync/ZMQ-sync.apsimx"
    ])

    return apsim

# Send a command, eg resume/set/get
def send_command(socket, command, args=None):
    socket.send_string(command, zmq.SNDMORE if args else 0)
    if args:
        for i, arg in enumerate(args):
            socket.send(msgpack.packb(arg), zmq.SNDMORE if i < len(args) - 1 else 0)

def terminate_apsim(apsim):
    apsim['apsim_socket'].close()
    apsim['process'].terminate()
    try:
        apsim['process'].wait(timeout=10)
    except subprocess.TimeoutExpired:
        apsim['process'].kill()
    if 'context' in apsim:
        apsim['context'].term()
