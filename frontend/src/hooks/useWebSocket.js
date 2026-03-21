import { useEffect, useRef, useState } from "react";
import { backendWsUrl } from "../api/client.js";

export default function useWebSocket(jobId) {
  const [messages, setMessages] = useState([]);
  const [isConnected, setIsConnected] = useState(false);
  const [lastMessage, setLastMessage] = useState(null);
  const [error, setError] = useState(null);

  const wsRef = useRef(null);
  const reconnectTimer = useRef(null);

  useEffect(() => {
    if (!jobId) return;

    const connect = () => {
      const ws = new WebSocket(`${backendWsUrl}/experiment-progress/${jobId}`);
      wsRef.current = ws;

      ws.onopen = () => {
        setIsConnected(true);
        setError(null);
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          setMessages((prev) => [...prev, data]);
          setLastMessage(data);
        } catch (e) {
          setError(e);
        }
      };

      ws.onclose = () => {
        setIsConnected(false);
        if (!reconnectTimer.current) {
          reconnectTimer.current = setTimeout(() => {
            reconnectTimer.current = null;
            connect();
          }, 1000);
        }
      };

      ws.onerror = (e) => {
        setError(e);
      };
    };

    connect();

    return () => {
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
      reconnectTimer.current = null;
      if (wsRef.current) wsRef.current.close();
    };
  }, [jobId]);

  return { messages, isConnected, lastMessage, error };
}

