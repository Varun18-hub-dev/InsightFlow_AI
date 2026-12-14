"use client";

import { useEffect, useRef, useState } from "react";
import { Mic, Square, Loader2 } from "lucide-react";
import toast from "react-hot-toast";
import { apiClient } from "@/lib/api";
import { VoiceTurnResponse } from "@/types";

const MAX_SECONDS = 30;

function pickMimeType(): string {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  for (const t of candidates) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(t)) return t;
  }
  return "";
}

export function VoiceButton({
  conversationId,
  fault,
  disabled,
  onStart,
  onResult,
  onError
}: {
  conversationId?: string;
  fault?: string;
  disabled?: boolean;
  onStart?: () => void;
  onResult: (res: VoiceTurnResponse) => void;
  onError?: () => void;
}) {
  const [state, setState] = useState<"idle" | "recording" | "sending">("idle");
  const [seconds, setSeconds] = useState(0);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      recorderRef.current?.stream.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const start = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = pickMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => e.data.size > 0 && chunksRef.current.push(e.data);
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        send(new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" }));
      };
      recorder.start();
      recorderRef.current = recorder;
      setSeconds(0);
      setState("recording");
      timerRef.current = setInterval(() => {
        setSeconds((s) => {
          if (s + 1 >= MAX_SECONDS) stop();
          return s + 1;
        });
      }, 1000);
    } catch (err) {
      console.error("Microphone error:", err);
      toast.error("Microphone permission denied or unavailable");
    }
  };

  const stop = () => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    if (recorderRef.current && recorderRef.current.state === "recording") {
      recorderRef.current.stop();
    }
  };

  const send = async (blob: Blob) => {
    if (blob.size === 0) {
      setState("idle");
      toast.error("No audio captured");
      return;
    }
    setState("sending");
    onStart?.();
    try {
      const res = await apiClient.voice.turn(blob, conversationId, fault);
      onResult(res);
      if (res.audio_base64 && res.audio_mime) {
        const audio = new Audio(`data:${res.audio_mime};base64,${res.audio_base64}`);
        audio.play().catch(() => undefined);
      }
    } catch (err: any) {
      console.error("Voice turn failed:", err);
      toast.error(err?.response?.data?.detail || "Voice request failed");
      onError?.();
    } finally {
      setState("idle");
    }
  };

  const busy = state === "sending";
  return (
    <button
      type="button"
      onClick={state === "recording" ? stop : start}
      disabled={disabled || busy}
      title={state === "recording" ? "Stop and send" : "Ask by voice"}
      className={`h-10 shrink-0 rounded-xl border px-3 flex items-center gap-1.5 text-sm transition-colors disabled:opacity-50 ${
        state === "recording"
          ? "border-red-300 bg-red-50 text-red-600 animate-pulse"
          : "border-gray-200 bg-white text-gray-600 hover:bg-gray-50"
      }`}
    >
      {busy ? (
        <Loader2 className="h-4 w-4 animate-spin" />
      ) : state === "recording" ? (
        <>
          <Square className="h-3.5 w-3.5 fill-current" />
          <span className="tabular-nums text-xs">{seconds}s</span>
        </>
      ) : (
        <Mic className="h-4 w-4" />
      )}
    </button>
  );
}
