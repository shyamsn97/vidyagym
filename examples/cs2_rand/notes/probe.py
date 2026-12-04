import socket,sys,time
s=socket.create_connection(("127.0.0.1",2121),timeout=5)
def run(cmd,wait=1.0):
    s.sendall((cmd+"\n").encode()); time.sleep(wait)
    s.settimeout(0.3); out=b""
    try:
        while True:
            d=s.recv(65536)
            if not d:break
            out+=d
    except Exception: pass
    return out.decode(errors="replace")
for c in sys.argv[1:]:
    print(">>",c); print(run(c)[-3000:])
