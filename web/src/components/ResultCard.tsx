import { useState } from "react";
import CorrectionForm from "./CorrectionForm";
import type { SearchResult } from "../types";

// app.py 검색과 같은 문자 2-gram (공백 무시)
function bigrams(s: string) {
  const t = s.replace(/\s+/g, "");
  return new Set(Array.from({ length: Math.max(t.length - 1, 0) }, (_, i) => t.slice(i, i + 2)));
}

// 핵심 정보가 원문 앞부분을 거의 그대로 옮긴 것이면 같은 문장이 두 번 보이므로 숨김
// (test 양성 57건 중 2-gram 80% 이상 겹침 7건)
function repeats(info: string, snippet: string) {
  const a = bigrams(info);
  const b = bigrams(snippet);
  return a.size > 0 && [...a].filter((g) => b.has(g)).length / a.size >= 0.8;
}

export default function ResultCard({ result: r }: { result: SearchResult }) {
  const [editing, setEditing] = useState(false);
  return (
    <div className="rounded border border-gray-200 bg-white p-4">
      <div className="flex items-center gap-2">
        {r.file_type && (
          <span className={`rounded px-2 py-0.5 text-xs ${r.source === "notion" ? "bg-amber-100" : "bg-gray-100"}`}>
            {r.file_type}
          </span>
        )}
        <h2 className="font-semibold">{r.project_name ?? "(프로젝트명 없음)"}</h2>
        <span className="ml-auto text-xs text-gray-400">{r.timestamp}</span>
      </div>
      <div className="mt-2 space-y-1 text-sm">
        {r.links.length > 0 && (
          <p>
            링크:{" "}
            {r.links.map((l, i) => (
              <span key={l.url}>
                {i > 0 && " · "}
                <a className="break-all text-blue-600 underline" href={l.url} target="_blank" rel="noreferrer">
                  {l.label ?? l.url}
                </a>
              </span>
            ))}
          </p>
        )}
        {r.link_purpose && <p className="text-gray-600">↳ {r.link_purpose}</p>}
        {r.location_hint && <p>위치: {r.location_hint}</p>}
        {r.due_date && <p className="text-red-600">마감: {r.due_date}</p>}
        {r.key_info && !repeats(r.key_info, r.snippet) && <p>{r.key_info}</p>}
        <p className="whitespace-pre-line text-gray-500">{r.snippet}</p>
      </div>
      {/* 노션 페이지는 추출 결과가 아니라 원본이라 정정할 칸이 없음 */}
      {r.source === "kakao" && (
        <button className="mt-2 text-xs text-gray-500 underline" onClick={() => setEditing(!editing)}>
          {editing ? "닫기" : "수정"}
        </button>
      )}
      {editing && <CorrectionForm result={r} onDone={() => setEditing(false)} />}
    </div>
  );
}
