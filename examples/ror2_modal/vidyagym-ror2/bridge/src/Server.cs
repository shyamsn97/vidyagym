using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

namespace VidyaGymBridge
{
    /// <summary>serve(port) / dispatch(request): newline-delimited JSON over TCP, one client at a time.</summary>
    public class Server
    {
        readonly int port;
        readonly Func<string, Dictionary<string, object>, string> handler;
        TcpListener listener;
        public Server(int port, Func<string, Dictionary<string, object>, string> handler) { this.port = port; this.handler = handler; }

        public void Start()
        {
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            var t = new Thread(Serve) { IsBackground = true, Name = "vidyagym-bridge" };
            t.Start();
            Plugin.Log("bridge listening on 127.0.0.1:" + port);
        }

        void Serve()
        {
            while (true)
            {
                try
                {
                    using (var c = listener.AcceptTcpClient())
                    {
                        c.NoDelay = true;
                        var stream = c.GetStream();
                        var rd = new StreamReader(stream, new UTF8Encoding(false));
                        var wr = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
                        string line;
                        while ((line = rd.ReadLine()) != null)
                        {
                            string reply;
                            try
                            {
                                var req = (Dictionary<string, object>)Json.Parse(line);
                                reply = handler((string)req["cmd"], req);
                            }
                            catch (Exception e)
                            {
                                Plugin.Log("protocol error: " + e);
                                reply = "{\"error\":" + Json.Quote(e.GetType().Name + ": " + e.Message) + "}";
                            }
                            wr.WriteLine(reply);
                        }
                    }
                }
                catch (Exception e) { Plugin.Log("client loop: " + e.Message); Thread.Sleep(100); }
            }
        }
    }
}
