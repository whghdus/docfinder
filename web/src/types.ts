// GET /search 응답 한 건
export type FileType = "공고" | "공지" | "회의" | "설문/투표" | "기타" | "노션";

export interface SearchResult {
  id: number; // 노션 페이지는 음수
  source: "kakao" | "discord" | "notion";
  timestamp: string;
  project_name: string | null;
  file_type: FileType | null;
  location_url: string | null;
  link_label: string | null; // 노션 페이지 이름, 링크 종류 또는 도메인
  location_hint: string | null;
  due_date: string | null; // YYYY-MM-DD
  key_info: string | null;
  keywords: string | null; // LLM 검색 핵심어 (공백 구분)
  link_purpose: string | null; // 링크가 무슨 자료인지 (LLM)
  link_desc: string | null; // 링크 주소 종류 설명 (검색용)
  snippet: string; // 최대 120자
  links: { url: string; label: string | null }[];
  score: number;
}

// POST /correction 요청
export interface Correction {
  id: number;
  field: keyof Pick<SearchResult, "project_name" | "file_type" | "location_url" | "due_date" | "key_info">;
  value: string | null;
  note?: string;
}
