content = """The New York Times
The Guardian
The Washington Post
The Wall Street Journal
Financial Times
BBC News
The Times
The Daily Telegraph
Bloomberg
Reuters
読売新聞 (Yomiuri Shimbun)
朝日新聞 (Asahi Shimbun)
毎日新聞 (Mainichi Shimbun)
産経新聞 (Sankei Shimbun)
日本経済新聞 (Nikkei)
共同通信 (Kyodo News)
NHKニュース (NHK News)
時事通信 (Jiji Press)
北海道新聞 (Hokkaido Shimbun)
中日新聞 (Chunichi Shimbun)
조선일보
중앙일보
동아일보
한겨레
경향신문
한국경제
서울신문
세계일보
연합뉴스
머니투데이
Le Monde
Le Figaro
Libération
Les Echos
France Inter
La Croix
Mediapart
France Info
L'Obs
Courrier International"""

import argparse, os
parser = argparse.ArgumentParser(description="Generate watermark text corpus.")
parser.add_argument("--output", default="data/watermark_texts.txt", help="Output text file path")
args = parser.parse_args()
os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
with open(args.output, "w", encoding="utf-8") as file:
    file.write(content)
