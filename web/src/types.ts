// GET /search 응답 한 건 (app.py의 docs 테이블 + score, snippet과 일치)
export type FileType = "공고" | "공지" | "회의" | "설문/투표" | "기타" | "노션";

export interface SearchResult {
  id: number; // 노션 페이지는 음수
  source: "kakao" | "notion";
  timestamp: string;
  project_name: string | null;
  file_type: FileType | null;
  location_url: string | null;
  link_label: string | null; // 노션 페이지 이름, 매칭 없으면 도메인
  location_hint: string | null;
  due_date: string | null; // YYYY-MM-DD
  key_info: string | null;
  keywords: string | null; // LLM 검색 핵심어 (공백 구분)
  link_purpose: string | null; // 링크가 무슨 자료인지 (앞뒤 대화로 LLM이 유추)
  link_desc: string | null; // 링크 주소 종류 설명 (검색용)
  snippet: string; // 카톡은 원문 앞 120자, 노션은 질문 낱말이 나오는 줄부터 120자
  links: { url: string; label: string | null }[]; // 원문의 모든 링크 (대표 링크 location_url 포함)
  score: number;
}

// POST /correction 요청
export interface Correction {
  id: number;
  field: keyof Pick<SearchResult, "project_name" | "file_type" | "location_url" | "due_date" | "key_info">;
  value: string | null;
  note?: string;
}
