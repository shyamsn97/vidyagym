import socket,sys,time
def conn():
    s=socket.create_connection(("127.0.0.1",2121),timeout=5); return s
def run(s,cmd,wait=0.8):
    s.sendall((cmd+"\n").encode()); time.sleep(wait); s.settimeout(0.3); out=b""
    try:
        while True:
            d=s.recv(1<<20)
            if not d:break
            out+=d
    except Exception:pass
    return out.decode(errors="replace")
if __name__=="__main__":
    s=conn()
    for c in sys.argv[1:]:
        print(">>",c);print(run(s,c)[-2500:])
