#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Incremental caption-based data distribution analyzer for GIGA training monitor.

Reads validation step rank*.json raw_prompts (read-only), classifies each caption
into image-generation-oriented categories (EN + ZH + multilingual cues, negative
clauses stripped), groups checkpoints dynamically by training run parsed from
train.log, caches per-step aggregates privately, and atomically publishes compact
data/caption_dist.json (NO raw captions, NO internal IPs).
"""
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

BJT = timezone(timedelta(hours=8))
DEFAULT_CACHE_PATH = "/root/train-monitor/caption_dist_cache.json"
DEFAULT_EXP_DIR = "/home/jovyan/pfs/users/zhanqian.wu/exp/giga_exp_image/stage_1_5b_qwen35_9b_tar_packed_init162k_20261215"
# Version tag to invalidate per-step cache when taxonomy/rules change
RULES_VERSION = 1

# Harmonized editorial palette inspired by reference donut chart (high legibility on both light & dark)
CATEGORIES = [
    ("portrait", "人物肖像与日常", "#4a6fd6"),
    ("fashion",  "服饰穿搭与时尚", "#8c52ad"),
    ("product",  "产品电商与静物", "#198276"),
    ("arch",     "建筑室内与街景", "#6e7b8d"),
    ("text",     "文字排版与海报", "#b84a83"),
    ("nature",   "自然风光与植物", "#5e8034"),
    ("food",     "美食饮品与餐饮", "#c95d47"),
    ("vehicle",  "交通工具与机械", "#b36a1a"),
    ("ui",       "UI 界面与图表",  "#2a8bb0"),
    ("art",      "艺术插画与动漫", "#6954b5"),
    ("animal",   "动物与生物",     "#7e5b47"),
    ("other",    "其他场景",       "#8c96a5"),
]
CAT_IDS = [c[0] for c in CATEGORIES]

# Strip negative mentions so "no people visible" / "no text overlays" don't cause false positives
NEG_RE = re.compile(
    r"\b(?:no|without|free of|lacks?|absence of)\s+(?:visible\s+|any\s+|other\s+|additional\s+|extra\s+|readable\s+|overlay\s+)*"
    r"(?:people|persons?|humans?|figures?|faces?|text|words?|letters?|writing|subtitles?|captions?|watermarks?|logos?|overlays?|labels?|numbers?|barcodes?|borders?|signatures?)\b",
    re.I,
)
NEG_ZH_RE = re.compile(r"(?:无|没有|不含|未出现)(?:任何)?(?:文字|水印|字幕|标题|人物|人像|标志|标识|Logo)")

# Each entry: (category_id, strong_regex, weak_regex)
# Strong match scores +3 in first 220 chars / +2 elsewhere; weak scores +1.5 / +1.
# Carefully ordered & weighted for real image-gen captions (EN + ZH + FR synthetic text).
RULES = [
    ("ui", re.compile(
        r"\b(?:screenshot|webpage|web page|website|user interface|ui layout|dashboard|infographic|"
        r"powerpoint|slide deck|digital slide|presentation slide|flow\s?chart|bar chart|line chart|"
        r"pie chart|scatter plot|diagram|spreadsheet|app interface|mobile app|browser window|"
        r"software interface|login screen|menu screen|table of data|data visualization)\b|"
        r"截图|界面|网页|仪表盘|仪表板|幻灯片|课件|流程图|柱状图|折线图|饼图|图表|表格|信息图|APP界面|应用界面",
        re.I), re.compile(
        r"\b(?:interface|menu|button|toolbar|sidebar|header text|module|plc|chart|graph|slide|app|ui|icon)\b|"
        r"模块|软件|电脑屏幕|手机屏幕|系统界面|选项",
        re.I)),
    ("text", re.compile(
        r"\b(?:poster|flyer|banner|billboard|book cover|magazine cover|album cover|newspaper|"
        r"greeting card|business card|ticket|boarding pass|receipt|invoice|certificate|diploma|"
        r"calligraphy|typography|handwritten note|neon sign|street sign|road sign|storefront sign|"
        r"shop sign|wooden sign|printed text|quote graphic|title card|comic speech|handwriting|"
        r"sur fond blanc|on peut lire|police|schrift|texto|escrito|leer|inscription reads|reads\s+['\"“”‘’])\b|"
        r"海报|宣传单|横幅|广告牌|招牌|书封|封面|杂志|报纸|贺卡|名片|票据|车票|发票|证书|书法|排版|字体|手写|标语|牌匾|对联|黑板报|白底文字|黑字|大字",
        re.I), re.compile(
        r"\b(?:labeled|printed|text|lettering|font|words?|caption|headline|title|signage|logo|emblem|motto|slogan|inscription|quote)\b|"
        r"字样|写着|印有|标题|文字|字母|汉字|英文|中文|标牌|标识|徽标",
        re.I)),
    ("art", re.compile(
        r"\b(?:illustration|digital art|digital painting|oil painting|watercolor|acrylic painting|"
        r"pencil sketch|charcoal drawing|line art|ink drawing|anime|manga|cartoon|comic book|chibi|"
        r"3d render|cgi|isometric|pixel art|vector art|graphic design|concept art|fantasy art|"
        r"surreal|abstract painting|collage|mosaic art|sculpture|statue|mural|graffiti|origami|embroidery)\b|"
        r"插画|数字艺术|油画|水彩|素描|线稿|手绘|水墨|国画|动漫|动画|卡通|漫画|二次元|3D渲染|三维渲染|像素风|矢量|雕塑|雕像|壁画|涂鸦|抽象画|艺术作品|绘本",
        re.I), re.compile(
        r"\b(?:painting|artwork|artistic|drawing|sketch|illustrated|stylized|fictional|painted|cartoonish|graphic)\b|"
        r"插图|绘画|画作|风格化|幻想|奇幻",
        re.I)),
    ("food", re.compile(
        r"\b(?:steak|burger|pizza|pasta|noodles?|ramen|sushi|dumplings?|salad|soup|sandwich|taco|"
        r"cake|pastry|cupcake|dessert|ice cream|chocolate|cookies?|bread|croissant|muffin|donut|"
        r"coffee|espresso|latte|matcha|tea|cocktail|wine|beer|juice|smoothie|breakfast|lunch|dinner|"
        r"meal|dish|cuisine|platter|seafood|lobster|shrimp|rice bowl|fried rice|bbq|barbecue|fruit|strawberr|apple|banana|orange|grape|berry)\b|"
        r"美食|食物|牛排|汉堡|披萨|意面|面条|拉面|寿司|饺子|沙拉|汤|三明治|蛋糕|甜点|冰淇淋|巧克力|饼干|面包|咖啡|奶茶|茶|鸡尾酒|红酒|啤酒|果汁|早餐|午餐|晚餐|料理|海鲜|烤肉|火锅|水果|草莓|西瓜|餐盘",
        re.I), re.compile(
        r"\b(?:food|plate|bowl|cup|mug|glass of|beverage|drink|edible|cooked|raw|marbled|baked|sliced|delicious|kitchen table|restaurant|dining|ingredients?|fork|spoon|chopsticks)\b|"
        r"盘子|碗|杯|饮品|饮料|菜肴|烹饪|食材|餐桌|餐厅",
        re.I)),
    ("animal", re.compile(
        r"\b(?:dog|puppy|cat|kitten|bird|eagle|owl|parrot|duck|goose|swan|penguin|horse|pony|"
        r"cow|bull|sheep|goat|pig|deer|fox|wolf|bear|lion|tiger|leopard|elephant|giraffe|zebra|"
        r"monkey|gorilla|panda|rabbit|bunny|hamster|squirrel|dolphin|whale|shark|turtle|frog|lizard|snake|"
        r"butterfly|bee|spider|dragonfly|fish|koi|goldfish|wildlife|pet|livestock|flock|herd)\b|"
        r"狗|小狗|犬|猫|小猫|猫咪|鸟|鹰|鸭|鹅|天鹅|企鹅|马|牛|羊|猪|鹿|狐狸|狼|熊|狮子|老虎|大象|长颈鹿|熊猫|兔子|松鼠|海豚|鲸鱼|鲨鱼|乌龟|青蛙|蛇|蝴蝶|蜜蜂|鱼|金鱼|锦鲤|宠物|野生动物|动物",
        re.I), re.compile(
        r"\b(?:fur|feathers?|paws?|tail|snout|beak|wings?|antlers?|mane|whiskers?|claws?|zoo|aquarium)\b|"
        r"羽毛|爪子|尾巴|翅膀|兽",
        re.I)),
    ("vehicle", re.compile(
        r"\b(?:sports car|race car|sedan|suv|convertible|coupe|pickup truck|truck|van|bus|coach|"
        r"motorcycle|motorbike|scooter|bicycle|mountain bike|e-bike|train|locomotive|subway|tram|"
        r"airplane|aircraft|jet|helicopter|fighter jet|boat|yacht|sailboat|ship|ferry|cruise ship|"
        r"spaceship|rocket|excavator|bulldozer|crane|tractor|tank|robot|drone|machinery|industrial machine|engine|turbine)\b|"
        r"跑车|赛车|轿车|越野车|卡车|货车|公交车|大巴|摩托车|电动车|自行车|山地车|火车|高铁|地铁|电车|飞机|客机|直升机|帆船|游艇|轮船|火箭|挖掘机|起重机|拖拉机|机器人|无人机|机械|发动机|发动机舱",
        re.I), re.compile(
        r"\b(?:car|vehicle|bike|wheel|tire|bumper|headlights?|dashboard|cockpit|highway|garage|parked|chassis|mechanical|gear|automobile|lincoln|bmw|mercedes|audi|toyota|honda|ford|tesla|ferrari|porsche)\b|"
        r"汽车|车辆|车轮|轮胎|车头|车尾|公路|停车场|机车",
        re.I)),
    ("nature", re.compile(
        r"\b(?:mountain|mountainous|valley|canyon|cliff|waterfall|river|lake|pond|ocean|sea|beach|shore|coastline|"
        r"island|desert|dune|forest|woods|jungle|meadow|grassland|prairie|field of|lawn|park|garden|backyard|"
        r"sunrise|sunset|rainbow|lightning|storm|snowy|glacier|volcano|autumn leaves|cherry blossom|"
        r"wildflower|bouquet|sunflower|rose|tulip|lotus|cactus|succulent|palm tree|pine tree|oak tree|fern|moss|mushroom)\b|"
        r"山脉|山峰|峡谷|悬崖|瀑布|河流|湖泊|池塘|海洋|大海|沙滩|海岸|岛屿|沙漠|森林|树林|草原|草坪|公园|花园|庭院|日出|日落|晚霞|彩虹|雪山|冰川|火山|秋叶|樱花|花朵|花束|向日葵|玫瑰|郁金香|荷花|仙人掌|松树|植物|自然风光|风景",
        re.I), re.compile(
        r"\b(?:trees?|flowers?|floral|leaves|foliage|grass|bushes?|plants?|sky|clouds?|hills?|rocks?|sand|water|nature|landscape|outdoor|scenic|botanical|sunlight)\b|"
        r"树木|花|草|叶子|天空|云朵|岩石|沙滩|户外风景|阳光",
        re.I)),
    ("arch", re.compile(
        r"\b(?:living room|bedroom|kitchen|bathroom|dining room|home office|office space|study room|"
        r"apartment|house exterior|villa|cabin|cottage|skyscraper|tower|cathedral|church|temple|mosque|"
        r"castle|palace|bridge|museum|library|hotel lobby|conference room|event space|auditorium|"
        r"restaurant interior|cafe interior|coffee shop|storefront|mall|corridor|hallway|staircase|balcony|patio|rooftop|"
        r"city street|alleyway|skyline|cityscape|village|courtyard|plaza|square|classroom|gymnasium|warehouse|factory|station|airport terminal)\b|"
        r"客厅|卧室|厨房|卫生间|浴室|餐厅室内|书房|办公室|公寓|别墅|小屋|摩天大楼|高楼|教堂|寺庙|城堡|宫殿|桥梁|博物馆|图书馆|酒店大堂|会议室|礼堂|咖啡馆|咖啡厅|商场|走廊|楼梯|阳台|露台|屋顶|街道|街景|小巷|天际线|城市|村庄|庭院|广场|教室|体育馆|仓库|工厂|车站|机场|建筑|室内设计|装修",
        re.I), re.compile(
        r"\b(?:indoor|interior|room|ceiling|wall|floor|window|door|facade|architecture|building|street|sidewalk|pavement|furniture|sofa|couch|bed|desk|chair|lamp|curtain|carpet|tiles?|concrete|brick|cobblestone)\b|"
        r"室内|房间|天花板|墙壁|地板|窗户|大门|家具|沙发|桌子|椅子|窗帘|建筑外观|街边",
        re.I)),
    ("product", re.compile(
        r"\b(?:headphones?|earbuds?|earcup|smartphone|phone case|laptop|keyboard|camera lens|watch|wristwatch|"
        r"necklace|bracelet|earrings?|ring on|jewelry|perfume|cosmetic|lipstick|skincare|serum|shampoo|bottle|"
        r"handbag|crossbody bag|backpack|wallet|luggage|suitcase|sneakers?|running shoe|nike shoe|boot|heels|"
        r"stationery|notebook|pen|pencil|coin|medal|vase|ceramic|mug|thermos|candle|toy|figurine|lego|"
        r"fabric|silk|velvet|textile|packaging|wrapped|box|product shot|still life|flat lay|top-down still|studio shot)\b|"
        r"耳机|手机|手机壳|笔记本电脑|键盘|相机|镜头|手表|腕表|项链|手链|耳环|戒指|首饰|珠宝|香水|化妆品|口红|护肤|瓶子|手提包|斜挎包|背包|钱包|行李箱|运动鞋|球鞋|靴子|高跟鞋|文具|硬币|花瓶|陶瓷|蜡烛|玩具|手办|丝绸|布料|包装盒|产品图|静物|平铺|电商",
        re.I), re.compile(
        r"\b(?:object|item|product|surface|texture|metallic|gold hardware|silver|glass|plastic|leather|cotton|wooden|arrangement|displayed|isolated on white|close-up of a|macro)\b|"
        r"物品|物件|纹理|材质|金属|皮革|木质|陈列|白底|特写",
        re.I)),
    ("fashion", re.compile(
        r"\b(?:fashion editorial|runway|catwalk|outfit|street style|lookbook|wedding dress|evening gown|bridal|"
        r"tuxedo|swimsuit|bikini|lingerie|cosplay|kimono|hanfu|saree|sari|cheongsam|qipao|"
        r"tattoo|manicure|nail art|makeup|lipstick look|eyeshadow|hairstyle|braids|dreadlocks|"
        r"polka-dot|sequined|embroidered dress|striped jersey|sportswear|athletic wear|leather jacket|denim jacket|trench coat)\b|"
        r"时尚|走秀|穿搭|街拍|婚纱|礼服|西装|西服|旗袍|汉服|和服|泳装|纹身|美甲|妆容|眼妆|发型|辫子|连衣裙|夹克|风衣|球衣|穿搭造型",
        re.I), re.compile(
        r"\b(?:wearing|dressed in|shirt|t-shirt|blouse|sweater|hoodie|coat|jacket|dress|skirt|jeans|shorts|pants|trousers|suit|vest|cap|hat|sunglasses|glasses|scarf|tie|heels|belt|accessory|accessories|headband|clothing|apparel|attire)\b|"
        r"身穿|穿着|衬衫|T恤|毛衣|卫衣|外套|裙子|牛仔裤|短裤|裤子|帽子|墨镜|眼镜|围巾|配饰|服饰|服装",
        re.I)),
    ("portrait", re.compile(
        r"\b(?:portrait|headshot|selfie|close-up of a (?:woman|man|girl|boy|person|child|baby|couple)|"
        r"young woman|young man|middle-aged|elderly (?:woman|man)|bride|groom|toddler|infant|newborn|"
        r"family photo|group photo|friends posing|two people|two men|two women|three people|four .*? women|"
        r"smiling .*? (?:woman|man|girl|boy|person)|crowd|ceremony|wedding|concert|athlete|player|dancer|singer|doctor|chef|teacher|student|soldier|police)\b|"
        r"人像|肖像|自拍|女孩|男孩|女人|男人|少女|少年|老人|婴儿|宝宝|情侣|夫妻|全家福|合影|合照|人群|婚礼|典礼|运动员|舞者|歌手|医生|厨师|老师|学生",
        re.I), re.compile(
        r"\b(?:woman|man|women|men|girl|boy|person|people|individual|subject|child|kid|baby|couple|crowd|face|hair|eyes|smile|smiling|standing|sitting|holding|walking|looking at|posing|torso|shoulder|hand|hands)\b|"
        r"人物|女性|男性|脸|头发|眼睛|微笑|站立|坐着|手持|行走|背影|肩膀|手部",
        re.I)),
]


def classify_caption(text):
    """Return (category_id, lang_code) for a single image caption."""
    s = (text or "").strip()
    if not s:
        return "other", "other"
    # Detect language cheaply
    head = s[:160]
    if any("\u4e00" <= ch <= "\u9fff" for ch in head):
        lang = "zh"
    elif any("a" <= ch.lower() <= "z" for ch in head):
        lang = "en"
    else:
        lang = "other"

    clean = NEG_RE.sub(" ", s)
    clean = NEG_ZH_RE.sub(" ", clean)
    lead = clean[:220]
    rest = clean[220:]

    best_cat = "other"
    best_score = 0.0
    for cid, strong, weak in RULES:
        sc = 0.0
        sc += 3.0 * len(strong.findall(lead))
        if rest:
            sc += 2.0 * min(3, len(strong.findall(rest)))
        sc += 1.4 * min(3, len(weak.findall(lead)))
        if rest:
            sc += 0.6 * min(4, len(weak.findall(rest)))
        if sc > best_score:
            best_score = sc
            best_cat = cid
    # Slight tie-break: require meaningful signal
    if best_score < 1.2:
        return "other", lang
    return best_cat, lang


def _short_run_label(dir_name):
    """Turn log dir name into concise tab label matching reference style."""
    m = re.search(r"stream-(\d{4})(?:-copy(\d+))?", dir_name)
    if m:
        mmdd, cpy = m.group(1), m.group(2)
        return f"{mmdd}-c{cpy}" if cpy else mmdd
    m2 = re.search(r"stream-copy(\d+)", dir_name)
    if m2:
        return f"init-c{m2.group(1)}"
    return dir_name[:12]


def _extract_data_io(text):
    """Extract (step, json_dict) pairs from DATA_IO log lines."""
    out = []
    for m in re.finditer(r"DATA_IO step=(\d+)\b[^\n{]*(\{[^\n]+)", text):
        try:
            d = json.loads(m.group(2))
            out.append((int(m.group(1)), d))
        except (ValueError, TypeError):
            pass
    return out


def _discover_runs(exp_dir):
    """Parse real training runs, step ranges, and exact consumed samples from train.log."""
    logs = Path(exp_dir) / "logs"
    if not logs.is_dir():
        return []
    runs = []
    for p in logs.glob("multi_pretrain-*master-0_23456"):
        tl = p / "train.log"
        if not tl.is_file():
            continue
        try:
            sz = tl.stat().st_size
            with tl.open("rb") as f:
                head = f.read(300_000).decode("utf-8", errors="replace")
                if sz > 300_000:
                    f.seek(max(300_000, sz - 500_000))
                    tail = f.read().decode("utf-8", errors="replace")
                else:
                    tail = head
        except OSError:
            continue
        h_io = _extract_data_io(head)
        t_io = _extract_data_io(tail)
        if not h_io and not t_io:
            continue
        s0 = h_io[0][0] if h_io else t_io[0][0]
        s1, d1 = t_io[-1] if t_io else h_io[-1]
        starts = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+.*?distributed world_size=(\d+)", head)
        start_bjt = starts[-1][0] if starts else ""
        world = int(starts[-1][1]) if starts else None

        # Exact cumulative consumed training samples for this run from DATA_IO JSON
        bos = d1.get("global_run_bos_samples")
        pfs = d1.get("global_run_pfs_samples")
        unk = d1.get("global_run_unknown_samples")
        sbos = d1.get("global_step_bos_samples")
        spfs = d1.get("global_step_pfs_samples")
        sunk = d1.get("global_step_unknown_samples")
        per_step = (
            int(sbos or 0) + int(spfs or 0) + int(sunk or 0)
            if sbos is not None or spfs is not None else None
        )
        if bos is not None or pfs is not None:
            bos_n = int(bos or 0)
            pfs_n = int(pfs or 0)
            unk_n = int(unk or 0)
            real_samples = bos_n + pfs_n + unk_n
            samples_source = "data_io_exact"
        elif per_step:
            bos_n = pfs_n = unk_n = 0
            real_samples = max(1, max(s0, s1) - s0 + 1) * per_step
            samples_source = "step_estimate"
        else:
            bos_n = pfs_n = unk_n = 0
            real_samples = 0
            samples_source = "unavailable"

        runs.append({
            "id": re.sub(r"-ibg[0-9a-f]{10}r\d+-master-0_23456$|-master-0_23456$", "", p.name),
            "label": _short_run_label(p.name),
            "start_bjt": start_bjt,
            "world_size": world,
            "io_start": s0,
            "io_end": max(s0, s1),
            "per_step_samples": per_step,
            "real_samples": real_samples,
            "bos_samples": bos_n,
            "pfs_samples": pfs_n,
            "unknown_samples": unk_n,
            "samples_source": samples_source,
            "mtime": int(p.stat().st_mtime),
        })
    # Sort chronologically so later restarts win overlapping resume steps
    runs.sort(key=lambda r: (r["start_bjt"], r["mtime"]))
    return runs


def _compute_dedup_chain_samples(runs):
    """Non-overlapping sample count along the latest winning run for each step 1..max_step."""
    if not runs:
        return 0
    # Build step -> per_step_samples map by chronological overwrite
    intervals = []
    max_s = 0
    for r in runs:
        ps = r.get("per_step_samples")
        if not ps:
            span = max(1, r["io_end"] - r["io_start"] + 1)
            ps = (r.get("real_samples") or 0) / span
        if ps > 0:
            intervals.append((r["io_start"], r["io_end"], ps))
            if r["io_end"] > max_s:
                max_s = r["io_end"]
    if not intervals:
        return 0
    # Sweep unique interval boundaries cleanly in O(R^2) where R < 50
    pts = sorted({s for a, b, _ in intervals for s in (a, b + 1)})
    total = 0.0
    for i in range(len(pts) - 1):
        lo, hi = pts[i], pts[i + 1] - 1
        if lo > hi:
            continue
        owner_ps = 0.0
        for a, b, ps in intervals:
            if a <= lo <= b:
                owner_ps = ps
        if owner_ps > 0:
            total += (hi - lo + 1) * owner_ps
    return int(round(total))


def _assign_run(step_num, runs):
    """Assign validation step checkpoint to the latest run covering it."""
    best = None
    for r in runs:
        if r["io_start"] <= step_num <= r["io_end"] + 200:
            best = r
    if best:
        return best["id"]
    # Fallback: closest earlier start
    earlier = [r for r in runs if r["io_start"] <= step_num]
    return earlier[-1]["id"] if earlier else (runs[0]["id"] if runs else "unknown")


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _save_json_atomic(path, obj, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    if mode is not None:
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
    os.replace(tmp, path)


def build_caption_dist(exp_dir=DEFAULT_EXP_DIR, data_dir=None, cache_path=DEFAULT_CACHE_PATH, force=False):
    """Incrementally analyze validation captions and publish data/caption_dist.json."""
    now = time.time()
    val_dir = Path(exp_dir) / "validation"
    if not val_dir.is_dir():
        return None
    cache = _load_json(cache_path, {})
    if cache.get("rules_version") != RULES_VERSION:
        cache = {"rules_version": RULES_VERSION, "steps": {}}
    step_cache = cache.setdefault("steps", {})

    runs = _discover_runs(exp_dir)
    step_dirs = sorted(
        [p for p in val_dir.iterdir() if p.is_dir() and re.match(r"^step-\d+$", p.name)],
        key=lambda p: p.name,
    )

    recent_names = {sd.name for sd in step_dirs[-2:]}
    changed = False
    for sd in step_dirs:
        sname = sd.name
        snum = int(sname.split("-")[1])
        prev = step_cache.get(sname)
        # Skip completed historical steps already cached to keep update.py <0.1s
        if not force and prev and sname not in recent_names:
            continue
        rfiles = sorted(sd.glob("rank*.json"))
        if not rfiles:
            continue
        sig = f"{len(rfiles)}:{int(max(f.stat().st_mtime for f in rfiles))}"
        if not force and prev and prev.get("sig") == sig:
            continue
        cats = Counter()
        langs = Counter()
        total = 0
        seen_cap = set()
        len_sum = 0
        for rf in rfiles:
            try:
                obj = json.loads(rf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            prompts = obj.get("raw_prompts") or obj.get("prompts") or []
            for ptxt in prompts:
                if not isinstance(ptxt, str) or not ptxt.strip():
                    continue
                total += 1
                len_sum += len(ptxt)
                seen_cap.add(ptxt[:120])
                cid, lg = classify_caption(ptxt)
                cats[cid] += 1
                langs[lg] += 1
        if total == 0:
            continue
        step_cache[sname] = {
            "step": snum,
            "sig": sig,
            "ranks": len(rfiles),
            "total": total,
            "unique": len(seen_cap),
            "avg_len": round(len_sum / total, 1),
            "cats": {cid: int(cats.get(cid, 0)) for cid in CAT_IDS},
            "langs": {k: int(v) for k, v in langs.items()},
        }
        changed = True

    if changed:
        _save_json_atomic(cache_path, cache, mode=0o600)
    elif not force and data_dir and os.path.isfile(os.path.join(data_dir, "caption_dist.json")):
        # Fast-path: no new checkpoints; refresh live run sample counts about once per minute
        out_p = os.path.join(data_dir, "caption_dist.json")
        try:
            if 0 <= now - os.path.getmtime(out_p) < 45:
                return None
        except OSError:
            pass

    # Aggregate overall & per-run (only runs that actually have >=1 validation checkpoint)
    by_run = {}
    all_cats = Counter()
    all_langs = Counter()
    all_total = 0
    all_unique = 0
    all_steps = []

    run_map = {r["id"]: r for r in runs}
    for sname, rec in sorted(step_cache.items(), key=lambda x: x[1]["step"]):
        snum = rec["step"]
        rid = _assign_run(snum, runs)
        all_steps.append(snum)
        all_total += rec["total"]
        all_unique += rec["unique"]
        for cid in CAT_IDS:
            all_cats[cid] += rec["cats"].get(cid, 0)
        for lg, cnt in rec["langs"].items():
            all_langs[lg] += cnt

        rb = by_run.setdefault(rid, {
            "cats": Counter(), "langs": Counter(),
            "total": 0, "unique": 0, "steps": [], "len_w": 0.0,
        })
        rb["steps"].append(snum)
        rb["total"] += rec["total"]
        rb["unique"] += rec["unique"]
        rb["len_w"] += rec["avg_len"] * rec["total"]
        for cid in CAT_IDS:
            rb["cats"][cid] += rec["cats"].get(cid, 0)
        for lg, cnt in rec["langs"].items():
            rb["langs"][lg] += cnt

    def pack_bucket(bid, label, cats_c, langs_c, cap_total, cap_unique, steps_list, avg_len, real_samples, meta=None):
        items = []
        est_sum = 0
        for cid, cname, color in CATEGORIES:
            cnt = int(cats_c.get(cid, 0))
            frac = (cnt / cap_total) if cap_total else 0.0
            pct = round(frac * 100.0, 2)
            est = int(round(real_samples * frac)) if real_samples else cnt
            est_sum += est
            items.append({
                "id": cid,
                "name": cname,
                "color": color,
                "count": est,
                "cap_count": cnt,
                "pct": pct,
            })
        items.sort(key=lambda x: (-x["cap_count"], 1 if x["id"] == "other" else 0))
        # Adjust rounding residual (usually +/- 1..3 samples) onto the largest category
        if real_samples and items and est_sum != real_samples:
            items[0]["count"] += (real_samples - est_sum)
        out_b = {
            "id": bid,
            "label": label,
            "total": int(real_samples) if real_samples else int(cap_total),
            "caption_total": int(cap_total),
            "unique": int(cap_unique),
            "step_min": min(steps_list) if steps_list else None,
            "step_max": max(steps_list) if steps_list else None,
            "num_steps": len(steps_list),
            "avg_len": round(avg_len, 1),
            "langs": {k: int(v) for k, v in langs_c.items()},
            "categories": items,
        }
        if meta:
            out_b.update(meta)
        return out_b

    # Sort runs newest-first after 整体 (matching reference screenshot 整体 | 最新 | ... | 最早)
    ordered_runs = sorted(runs, key=lambda r: (r["start_bjt"], r["io_end"]), reverse=True)
    displayed_runs = [r for r in ordered_runs if by_run.get(r["id"]) and by_run[r["id"]]["total"]]
    short_runs = [r for r in ordered_runs if r not in displayed_runs]

    displayed_real_total = sum(r["real_samples"] for r in displayed_runs)
    displayed_bos_total = sum(r["bos_samples"] for r in displayed_runs)
    displayed_pfs_total = sum(r["pfs_samples"] for r in displayed_runs)
    short_runs_samples = sum(r["real_samples"] for r in short_runs)
    dedup_chain_samples = _compute_dedup_chain_samples(runs)

    # For 整体, weight category proportions across displayed runs by each run's REAL consumed samples
    # so larger runs (e.g. copy14 1.08亿) carry proportional weight, not just val-checkpoint count!
    weighted_cats = Counter()
    weighted_langs = Counter()
    weighted_len_num = 0.0
    weighted_den = 0.0
    for r in displayed_runs:
        rb = by_run[r["id"]]
        w = float(r["real_samples"]) if r["real_samples"] else float(rb["total"])
        rtot = float(rb["total"])
        if rtot <= 0 or w <= 0:
            continue
        for cid in CAT_IDS:
            weighted_cats[cid] += (rb["cats"].get(cid, 0) / rtot) * w
        for lg, cnt in rb["langs"].items():
            weighted_langs[lg] += (cnt / rtot) * w
        weighted_len_num += (rb["len_w"] / rtot) * w
        weighted_den += w

    all_avg_len = (weighted_len_num / weighted_den) if weighted_den else 0.0
    overall_items = []
    ov_est_sum = 0
    for cid, cname, color in CATEGORIES:
        w_cnt = weighted_cats.get(cid, 0.0)
        frac = (w_cnt / weighted_den) if weighted_den else 0.0
        est = int(round(displayed_real_total * frac)) if displayed_real_total else int(round(all_cats.get(cid, 0)))
        ov_est_sum += est
        overall_items.append({
            "id": cid,
            "name": cname,
            "color": color,
            "count": est,
            "cap_count": int(all_cats.get(cid, 0)),
            "pct": round(frac * 100.0, 2),
        })
    overall_items.sort(key=lambda x: (-x["count"], 1 if x["id"] == "other" else 0))
    if displayed_real_total and overall_items and ov_est_sum != displayed_real_total:
        overall_items[0]["count"] += (displayed_real_total - ov_est_sum)

    ov_langs = {}
    for lg in set(all_langs.keys()) | set(weighted_langs.keys()):
        ov_langs[lg] = int(round(weighted_langs.get(lg, 0.0)))

    buckets = [{
        "id": "all",
        "label": "整体",
        "total": int(displayed_real_total),
        "caption_total": int(all_total),
        "unique": int(all_unique),
        "step_min": min(all_steps) if all_steps else None,
        "step_max": max(all_steps) if all_steps else None,
        "io_start": min((r["io_start"] for r in displayed_runs), default=None),
        "io_end": max((r["io_end"] for r in displayed_runs), default=None),
        "num_steps": len(all_steps),
        "avg_len": round(all_avg_len, 1),
        "bos_samples": int(displayed_bos_total),
        "pfs_samples": int(displayed_pfs_total),
        "dedup_samples": int(dedup_chain_samples),
        "short_runs_count": len(short_runs),
        "short_runs_samples": int(short_runs_samples),
        "overlap_samples": max(0, int(displayed_real_total - dedup_chain_samples)),
        "langs": ov_langs,
        "categories": overall_items,
    }]

    for r in displayed_runs:
        rid = r["id"]
        rb = by_run[rid]
        is_current = (r is ordered_runs[0])
        buckets.append(pack_bucket(
            rid,
            r["label"],
            rb["cats"], rb["langs"], rb["total"], rb["unique"], rb["steps"],
            rb["len_w"] / rb["total"],
            r["real_samples"],
            meta={
                "start_bjt": r["start_bjt"],
                "world_size": r["world_size"],
                "per_step_samples": r["per_step_samples"],
                "bos_samples": r["bos_samples"],
                "pfs_samples": r["pfs_samples"],
                "io_start": r["io_start"],
                "io_end": r["io_end"],
                "samples_source": r["samples_source"],
                "current": is_current,
            },
        ))

    out = {
        "version": 2,
        "rules_version": RULES_VERSION,
        "generated_at": round(now, 1),
        "generated_bjt": datetime.fromtimestamp(now, BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "source": "data_io_consumed_samples_and_val_caption_sampling",
        "num_runs": len(displayed_runs),
        "num_steps": len(all_steps),
        "total_samples": int(displayed_real_total),
        "dedup_samples": int(dedup_chain_samples),
        "short_runs_count": len(short_runs),
        "short_runs_samples": int(short_runs_samples),
        "total_captions": int(all_total),
        "buckets": buckets,
    }
    if data_dir:
        out_path = os.path.join(data_dir, "caption_dist.json")
        _save_json_atomic(out_path, out)
    return out


if __name__ == "__main__":
    import sys
    out_dir = "/home/jovyan/pfs/users/zhanqian.wu/code/model_exp/monitor/data"
    force = "--force" in sys.argv
    res = build_caption_dist(data_dir=out_dir, force=force)
    if res:
        print(f"OK {res['generated_bjt']} runs={res['num_runs']} steps={res['num_steps']} total_samples={res['total_samples']} dedup={res['dedup_samples']} captions={res['total_captions']}")
        for b in res["buckets"][:4]:
            print(f"  [{b['label']}] io={b.get('io_start')}..{b.get('io_end')} total={b['total']} caps={b['caption_total']} avgLen={b['avg_len']}")
            for it in b["categories"][:5]:
                print(f"    {it['name']:10s} {it['count']:11d}  {it['pct']:6.2f}%")
