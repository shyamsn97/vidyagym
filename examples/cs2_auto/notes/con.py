import socket,sys,time
s=socket.create_connection(("host.docker.internal" if len(sys.argv)>2 and sys.argv[2]=="h" else "127.0.0.1",int(__import__("os").environ.get("P",2121))),timeout=5)
s.settimeout(1.0)
for c in sys.argv[1].split("|"):
    s.sendall((c+"\n").encode()); time.sleep(1.5)
buf=b""
t=time.time()
while time.time()-t<2:
    try:
        d=s.recv(65536)
        if not d:break
        buf+=d
    except Exception: break
print(buf.decode(errors="replace")[-3000:])
