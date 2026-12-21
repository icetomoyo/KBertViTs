# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Zero-FFmpeg Whisper ASR round-trip scorer for synthetic distillation quality gating.

Uses ``transformers`` + ``openai/whisper-small`` (MIT) directly on mono audio read via
``kbertvits.audio_io.read_audio_native_mono`` and resampled to 16 kHz via SciPy, with
Traditional-to-Simplified Chinese canonicalization so Whisper traditional outputs do
not falsely inflate Mandarin CER.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from kbertvits.audio_io import read_audio_native_mono
from kbertvits.train.manifest import resolve_audio_path

# Compact Traditional -> Simplified CJK mapping covering common Whisper Chinese variants.
_TRAD_CHARS = (
    "萬與專業叢東絲兩嚴喪個豐臨為麗舉麼義烏樂喬習鄉書買亂爭於虧雲亞產畝親褻億僅從倉儀們價眾優夥會傘偉傳傷倫偽佇體餘佛作你傭佩佳併來例供依俠侶偵側僑儂係促俄俊俗保信修俯俱倉倍們倒候倚借倡倦倫倉債傾僅像僑僕偽僥僧價億儀億儉儒儘償優儲允兒兌克免兒黨蘭關興茲養兼獸內岡冊再寫軍農冠沖決況冷准涼凌減湊凜凝幾鳳憑凱出擊函鑿刀分切劃劉則剛創刪別判利刮到制刷券刺刻劑剪副割創劃劇劉劍力功加助努劫勵勁勞勢勳勸勻包匆匯匱區醫華協單賣衛卻廠廳歷厲壓厭廁廂廈廚廄去縣參雙發變敘疊葉號嘆嘰吁嗎吧噸聽啟吳吶吸吹吻吼呀呆呈告員嗚呢周味呵呼命和咱咳咸咽哀品哄哇哈響啞嘩噥喲員哥哦哨哩哪哭哮哲哺哼哽唪唄唆唇唉唐唑唔唬售唯唱唳唸唾啃商啊問啟啡啥啦啪喀喂喃善喇喉喊喋喏喑喔喘喜喝喧喪喬單喵噴喻嗅嗆嗇嗎嗓嗚嗜嗟嗡嗣嗤嗥嗦嗨嗪嗯嘆嘈嘉嘔嘗嘛嘟嘩嘮嘯嘲嘴嘶嘸嘹嘻嘿噁噥噦噯噬噢器噩噪噫噬噱噶噸噹嚀嚇嚏嚕嚙嚥嚴嚶囀囁囂囈囊回因團園困圍固國圖圓圈聖在場壞坐坑塊堅壇坡坤坦坪執培基堂堆墮堡堤堪報場塊瑩塑塔塗塘塞填塢塵境墊墓牆增墜墨墮墳墾壁壇壓壑壘壞壟壢"
    "壯壽夠夢夥大天太夫央失頭夷夾奪奇奈奉奮獎奧奪奮女奴奶奸好如婦媽妖妙妥妨妮妹妻姆姊始姐姑姓委姚姜姦姨姪姬姻姿威娃婁娘娛娜娟娥娩娛娶娼婆婉婚婢婦媒媚媛媳媽嫁嫂嫉嫌嫖嫩媯嫻嬋嬌嬈嬉嬰嬪嬸懶壞學孫寧宅宇守安宋完宏宗官宙定宛宜寶實客宣室宮害宴宵家容寬賓宿寂寄寅密寇富寒寓寢察寡實寧審寫寬寵寶寸對寺尋導壽將專尊對小少爾尖塵尚嘗尤就屍尺尼盡尾局層居屈屆屋屏展屬屠屢層履屬屯山歲豈崗嵐島嶺嶽岸峽峨峰峻崇崎崑崔崖崗崙崎崑嵐嵩嶺嶼嶽巖巔川州巡巢工左巧巨差己已巴巷幣帥師帳帶常幀幫幕幟幣幫幹平年並幸幹幻幼幽廣莊慶庇床序底店廟庚府龐廢庫應底庖店廟廚廂廈廠廢廣廬廳延廷建開異棄弄弊式弓引弗弘張彌弦彎強彈歸當錄彙形彩彬彭影彷役彼往征待律後徐徑徒得從御復循微徵德徹心必憶忌忍志忘忙忠快念忽忿態怎怒怕怖思怠急怨總懟恆恕恢恤恨恩恪恭息恰懇惡惱悄悉悌悍悔悖悟悠患悅您懸憫悲悼情驚惋惑惕惜惟惠惡惰惱想惶惹愁愈愉意愚愛感愧慈態慌慎慕慘慢慣慧慨慶憂憊憐憑憲憶懇應懷懣懲懶懷懸懺懼懾戀戈戲成我戒或戰截戮戲戴戶房所扁扇手才扎撲打扔托扛扣扦執擴掃揚扭扮扯擾扳扶批抵扼找承技抄把抑抒抓投抖抗折撫拋摳掄搶護報抨披抬抱抵抹押抽拂拆拇拉拋拌拍拎拐拒拓拔拖拗拘拙招拜擬攏揀擁攔擰撥擇括拭拮拯拱拳拴拷拼拽拾拿持掛指按挎挑挖摯攣撾撻挾撓擋掙擠揮挨挪挫振挺挽捂捅捆捉捍捎捏捐捕撈損撿換搗捧據捶捷捺捻掀掂掃掄掇授掉掌掏掐排掖掘掙掛掠採探掣接控推掩措掬掰據擄擅擇擊擋操擎擒擔據擠擦擬擱擲擴擺攀攏攔攘攙攜攝攢攤攪攬支收改攻放政故效敵敏救敗教斂敝敞敢散敦敬數敲整敷文齋斌斐斑鬥料斜斥斷斯新方施旁旅旋族旗無既日旦舊旨早旬旭旱旺昂昆昇昌明昏易昔星映春昧昨昭是時晉晏曬曉晚晝晨普景晰晴晶智暫暄暇暑暖暗暢暫暮暴曆曉曖曠曬曲更書曹曼曾替最會月有朋服朗望朝期木未末本術朱朴機殺雜權條來楊傑極構槍楓櫃檸查標棧棟欄樹棲樣校核根格栽桂桃框案桌桐桑檔橋樺檜樁夢梧梨梭梯械梳檢棉棋棍棒棕棗棘棚棟棠棧森棲棵棺槨椅植椎椒椰楊楓楔楚業極楷楹樓概榆欖鬱構槍槎槐槓樣標槽模權橫櫻欄權次歡欣歐欲欺款欽歇歉歌歐歎歡止正此步武歧歲歷歸死殲殘段殺殼毀殿母每毒比畢毛毫氣氫氧氨氮氯水永汁求匯漢汗汝江池污湯汪汰汲決汽沃沈沉沐沒沖沙溝沒滄滬沫淺法泛泡波泣泥注淚泰泳泵瀉潑澤潔洋灑洗洛洞津洩洪洲活洽派流淺漿澆濁測濟瀏渾濃浙浚浜浍浣浦浩浪浮浴海浸塗消涉湧涎涕濤澇淶漣渦渙滌潤澗漲澀澱淵漸漁滲溫游渾湊湖湘湛湧湯源溝滅溫準溜溝溢溪溯溶溺濕溫滑準溜滄滅滌滎滬滯滲滴滾滿漁漂漆漏演漠漢漣漫漬漲漸漿潑潔潘潛潞潢潤潦潭潮潯潰潤澄澆澈澎瀾澡澤濃濁濕濟濤濫濱濺濾瀆瀉瀋瀏瀑瀕瀘瀝瀟瀕濾瀾彌灣火滅燈灰靈災燦煬爐炊炎炒炔炕燉炙炫炮炳炸點煉熾爍爛烴烈烘烤煩燒燴燙燼熱烯烷烹烽焉焊煥燜照煮煲煽熄熊熏熔熙熟熨熬熱燃燈燉燒燕營燥燦燭燴燼燾爍爐爛爪爬愛爵父爺爸爽爾牆片版牌牘牙牛牡牢牧物牽特犧犯狀猶狂狄狐狗狠狡獨狹獅猙獄狸狼獵獼猛猜豬貓獻猴猶猾猿獄獅獎獨獪獰獲獵獸獻獺玄率玉王玖瑪玩環現玲玻珊珍琺班球理琉瑣琢琥琦琪琬琮琳琴琵琶瓊瑕瑞瑟瑰瑤瑣瑪瑩瑰璋瑾璀璃環璽瓊瓣瓦瓶瓷產用田由甲申電男甸畫暢界畏畔留畜略番畫異當疇疆疊疏疑療疫瘋疲疼疾症痕痘痛痢痣痙瘐瘓痰痺痴痹瘋瘍瘓瘟瘠瘡瘤瘦瘧瘼療癆癇癉癌癘癒癖癤癥癟癡癢癤癩癬癮癰癱癲發白百皂的皆皇皓皮皺盆盈益盞鹽監盒盔蓋盜盤盛盟盡監盤盧目盲直相盼盾省眉看真眠眨眩眶眷眼眾著睜睞睡督睦睫睬睹瞄瞅瞇瞌瞎瞑瞞瞧瞪瞬瞭瞰瞳瞻瞼矇瞿矗矛矜矢知矯短矮石砂砌砍研磚硨硯碼砂砲破砸礫礎碩碭確碼碾磁磅磊磋磐確碼磨磬磯磷磺礁礎礙礦礪礫礬示禮社祈視祖神祥票祭禁祿禪禍福禦禧禮禱禿秀私秋種科秒秘租秤秦秧秩積稱移稅程稍種稱稿穀穗穆積穎穩穫穴究窮空穿突竊窄窈窯窒窗窩窟窮窯窺竄竅竇竊立站競竟章童竭端競竹竺筆筍符笨第筆等筋筍筏筑筒答策篩箏籌簽簡算管箭箱篇築篙篩篡篤篩篷篾簍簇簞簡簧簪簫簽簾簿籃籌籍籠簽籬籮米類籽粉粒粗粘糧粹精糊糕糖糞糟糠糧糯糰系糾紀約紅納紐純紗綱納紙級紛素紡索緊紫紮累細紳紹組終絆經結繞繪給絢絳絡絕絞統絲絹綁綏經綜綠維綱網綴綵綸綺綻綽綾綿緊緋綠緒線緞緩締編緣緯縛縣縫縮縱總績繁繃繆繅織繕繞繪繳繼繽續纏纓纖纜缸缺罐網羅罰罷罵羈羊美群羨義羽翁翅習翔翹翠翰翱翻翼耀老考者而耐耍耕耗耘耙耳聳恥耽聊聖聘聚聞聯聰聲聳職聽聾肅肆肉肌肋肖肚肝腸股肢肥肩肯育肺腎腫脹脅胃膽背胎胖胚勝胞胡脈脛脫脹脾腋腎腐腕腥腦腫腳腸腹腺膩騰腿膀膏膚膠膜膝膨膳膩膞膽膿臂臃臆臉臍臘臏臟臣臥臨自臭至致興舉舊舌舍舒舔舞舟航艦艙般舵船艦良艱色艷藝艾節芋芍芒芙芝芟葦藥蘆蘇蘊蘋蘑蘭蘿處虛虜號虧蟲蝕蟻螞蟬蟯蟲蟹蠍蠟蠣蠱蠶蠻血行術街衛衝衡衣補表衫襯衰衷袋袍袖襪裡裝裕裘裙補裝褲裡製複褲襇襖襲襯襪西要覆見觀規覓視覽覺覽角解觸言訂計訊討訓託記訛訝訟訣訥訪設許訴診註證評詛識詐訴詞詢試詩話該詳誇譽誌認誑誓誕誘語誠誡誣誤誦誨說誰課誼調諂諒談請諾謀謁謂謄謊謎謐謔謗謙講謝謠謨謫謬謹證譚譜識證譯議護譽讀變讓讚谷豆豈豐豎豬貓貝貞負財貢貧貨販貪貫責貯貫貳貴貶買貸費貼貽貿賀賂賃賄資賈賊賑賒賓賜賞賠賢賣賤賦質賬賭賴賺購賽贅贈贊贏贍贓贖贛赤赦走趙趕趨趟躍趾跑距跟跡踐踴踏踐蹊蹤躍躁躊躍躋躑躓身車軋軌軍軒軟較載輔輕輛輝輟輩輪輯輸輻轉轍轟辛辭辦辨辯農迅迎近返還這進遠違連遲迫述迷跡追退送適逃逆選遜透逐遞途逕逗這通逛逝逞速造逢連逮週進逸逼逾遁遂遇遊運遍過遏遐遑道達違遙遜遞遠遣適遭遮遲遵遷選遺遼邁還邇邊邏邐邑鄧那邦邪郵邱鄰郁郊郎鄭鄰酒配酌釘針釣鈔鐘鋼鈉鑰欽鈞鎢鉤鈕錢鉗鑽鉀鐵鉑鈴鉛鉚鈰鉉鉈鉍鈮鈹鐸銬銠鉺銪鋏鋣鋥鋦鋨鋮鋰鋁銅銦鎧鍘銖銑鋌銩鏵銓鎩鉿銚鉻銘錚銫鉸銥鏟銃鐋銨銀銣鑄鐒鋪鋙錸鋱鏈鏗銷鎖鋰鋤鍋鋯鋨鏽銼鋁鋅鋇鋌鋒鋟鋦鍩錯錨錛錁錕錫錮鑼錘錐錦鍁錒錠鍵鋸錳錙鍥鍈鍩鏘鍶鍔鍤鍬鍾鍛鎪鍰鍬鍍鎂鏤鎡鏌鎮鎛鎘鑷鐫鎳鎿鎦鎬鎊鎰鎵檳鏢鏜鏝鏍鏞鏡鏑鏃鏇鏐鐔鐓鑭譜鏹鐃鐋鐐鐒鐓鐘鐙鐠鐦鐧鐨鐫鐮鐲鐳鐵鐸鐺鐿鑄鑑鑒礦鑠鑢鑣鑥鑭鑰鑱鑲鑷鑼鑽鑾鑿長門閃閉問闖閏閒間悶閘鬧閨聞閩閥閣閤閱閹閻闡闊闌闍闆闈闊闋闔闕闖關闡闢阜隊陽陰陣階際陸陳降限陝院除隕險陪陰陳陵陶陷陸陽隄隅隆隊隋隍階隔隕隘隙際障隱鄰隨險隱隸隻雄雅集雇雌雙雛雜雞離難雨雪雲零雷電需震霧露霸霹靂青靜非靠面革鞋鞏鞠鞭韋韌韓音韻頁頂頃項順須頊頌預頑頒頓頗領頜頡頤頭頰頷頸頹頻顆題額顎顏顓願顛類顧顫顯風飆飛食飢飯飲飼飽飾餃餅餉養餌餐餒餓餘餚餛餞餡館饋餾饅饃饒饑首香馬馭馱馴馳驅駁驢駔駛駟駙駒駐駝駕驛駘驍罵驕驗駭駱駿騁騎騍騙騷驅騾驀驁驃驄驅驍驕驗驚驛驟驢驥驤骨體高髮鬆鬍鬥鬧鬱鬼魁魂魅魔魚魯鮮鯉鯨鱷鳥鳴鳳鴉鴨鴻鵝鶴鷹鷲鸞鹹鹽麗麥麵麻黃點黨鼓鼠鼻齊齒齡龍龜"
)
_SIMP_CHARS = (
    "万与专业丛东丝两严丧个丰临为丽举么义乌乐乔习乡书买乱争于亏云亚产亩亲亵亿仅从仓仪们价众优伙会伞伟传伤伦伪伫体余佛作你佣佩佳并来例供依侠侣侦侧侨侬系促俄俊俗保信修俯俱仓倍们倒候倚借倡倦伦仓债倾仅像侨仆伪侥僧价亿仪亿俭儒尽偿优储允儿兑克免儿党兰关兴兹养兼兽内冈册再写军农冠冲决况冷准凉凌减凑凛凝几凤凭凯出击函凿刀分切划刘则刚创删别判利刮到制刷券刺刻剂剪副割创划剧刘剑力功加助努劫励劲劳势勋劝匀包匆汇匮区医华协单卖卫却厂厅历厉压厌厕厢厦厨厩去县参双发变叙叠叶号叹叽吁吗吧吨听启吴呐吸吹吻吼呀呆呈告员呜呢周味呵呼命和咱咳咸咽哀品哄哇哈响哑哗哝哟员哥哦哨哩哪哭哮哲哺哼哽唪呗唆唇唉唐唑唔唬售唯唱唳念唾啃商啊问启啡啥啦啪喀喂喃善喇喉喊喋喏喑喔喘喜喝喧丧乔单喵喷喻嗅呛啬吗嗓呜嗜嗟嗡嗣嗤嗥嗦嗨嗪嗯叹嘈嘉呕尝嘛嘟哗唠啸嘲嘴嘶呒嘹嘻嘿恶哝哕嗳噬噢器噩噪噫噬噱噶吨当宁吓嚏噜啮咽严嘤转嗫嚣呓囊回因团园困围固国图圆圈圣在场坏坐坑块坚坛坡坤坦坪执培基堂堆堕堡堤堪报场块莹塑塔涂塘塞填坞尘境垫墓墙增坠墨堕坟垦壁坛压壑垒坏垄历"
    "壮寿够梦伙大天太夫央失头夷夹夺奇奈奉奋奖奥夺奋女奴奶奸好如妇妈妖妙妥妨妮妹妻姆姊始姐姑姓委姚姜奸姨侄姬姻姿威娃娄娘娱娜娟娥娩娱娶娼婆婉婚婢妇媒媚媛媳妈嫁嫂嫉嫌嫖嫩妫娴婵娇娆嬉婴嫔婶懒坏学孙宁宅宇守安宋完宏宗官宙定宛宜宝实客宣室宫害宴宵家容宽宾宿寂寄寅密寇富寒寓寝察寡实宁审写宽宠宝寸对寺寻导寿将专尊对小少尔尖尘尚尝尤就尸尺尼尽尾局层居屈届屋屏展属屠屡层履属屯山岁岂岗岚岛岭岳岸峡峨峰峻崇崎昆崔崖岗仑崎昆岚嵩岭屿岳岩巅川州巡巢工左巧巨差己已巴巷币帅师帐带常帧帮幕帜币帮干平年并幸干幻幼幽广庄庆庇床序底店庙庚府庞废库应底庖店庙厨厢厦厂废广庐厅延廷建开异弃弄弊式弓引弗弘张弥弦弯强弹归当录汇形彩彬彭影仿役彼往征待律后徐径徒得从御复循微征德彻心必忆忌忍志忘忙忠快念忽忿态怎怒怕怖思怠急怨总怼恒恕恢恤恨恩恪恭息恰恳恶恼悄悉悌悍悔悖悟悠患悦您悬悯悲悼情惊惋惑惕惜惟惠恶惰恼想惶惹愁愈愉意愚爱感愧慈态慌慎慕惨慢惯慧慨庆忧惫怜凭宪忆恳应怀懑惩懒怀悬忏惧慑恋戈戏成我戒或战截戮戏戴户房所扁扇手才扎扑打扔托扛扣扦执扩扫扬扭扮扯扰扳扶批抵扼找承技抄把抑抒抓投抖抗折抚抛抠抡抢护报抨披抬抱抵抹押抽拂拆拇拉抛拌拍拎拐拒拓拔拖拗拘拙招拜拟拢拣拥拦拧拨择括拭拮拯拱拳拴拷拼拽拾拿持挂指按挎挑挖挚挛挝挞挟挠挡挣挤挥挨挪挫振挺挽捂捅捆捉捍捎捏捐捕捞损捡换捣捧据捶捷捺捻掀掂扫抡掇授掉掌掏掐排掖掘挣挂掠采探掣接控推掩措掬掰据掳擅择击挡操擎擒担据挤擦拟搁掷扩摆攀拢拦攘搀携摄攒摊搅揽支收改攻放政故效敌敏救败教敛敝敞敢散敦敬数敲整敷文斋斌斐斑斗料斜斥断斯新方施旁旅旋族旗无既日旦旧旨早旬旭旱旺昂昆升昌明昏易昔星映春昧昨昭是时晋晏晒晓晚昼晨普景晰晴晶智暂暄暇暑暖暗畅暂暮暴历晓暧旷晒曲更书曹曼曾替最会月有朋服朗望朝期木未末本术朱朴机杀杂权条来杨杰极构枪枫柜柠查标栈栋栏树栖样校核根格栽桂桃框案桌桐桑档桥桦桧桩梦梧梨梭梯械梳检棉棋棍棒棕枣棘棚栋棠栈森栖棵棺椁椅植椎椒椰杨枫楔楚业极楷楹楼概榆榄郁构枪槎槐杠样标槽模权横樱栏权次欢欣欧欲欺款钦歇歉歌欧叹欢止正此步武歧岁历归死歼残段杀壳毁殿母每毒比毕毛毫气氢氧氨氮氯水永汁求汇汉汗汝江池污汤汪汰汲决汽沃沈沉沐没冲沙沟没沧沪沫浅法泛泡波泣泥注泪泰泳泵泻泼泽洁洋洒洗洛洞津泄洪洲活洽派流浅浆浇浊测济浏浑浓浙浚浜浍浣浦浩浪浮浴海浸涂消涉涌涎涕涛涝涞涟涡涣涤润涧涨涩淀渊渐渔渗温游浑凑湖湘湛涌汤源沟灭温准溜沟溢溪溯溶溺湿温滑准溜沧灭涤荥沪滞渗滴滚满渔漂漆漏演漠汉涟漫渍涨渐浆泼洁潘潜潞潢润潦潭潮浔溃润澄浇澈澎澜澡泽浓浊湿济涛滥滨溅滤渎泻沈浏瀑濒泸沥潇濒滤澜弥湾火灭灯灰灵灾灿炀炉炊炎炒炔炕炖炙炫炮炳炸点炼炽烁烂烃烈烘烤烦烧烩烫烬热烯烷烹烽焉焊焕焖照煮煲煽熄熊熏熔熙熟熨熬热燃灯炖烧燕营燥灿烛烩烬焘烁炉烂爪爬爱爵父爷爸爽尔墙片版牌牍牙牛牡牢牧物牵特牺犯状犹狂狄狐狗狠狡独狭狮狰狱狸狼猎猕猛猜猪猫献猴犹猾猿狱狮奖独狯狰获猎兽献獭玄率玉王玖玛玩环现玲玻珊珍珐班球理琉琐琢琥琦琪琬琮琳琴琵琶琼瑕瑞瑟瑰瑶琐玛莹瑰璋瑾璀璃环玺琼瓣瓦瓶瓷产用田由甲申电男甸画畅界畏畔留畜略番画异当畴疆叠疏疑疗疫疯疲疼疾症痕痘痛痢痣痉瘐痪痰痹痴痹疯疡痪瘟瘠疮瘤瘦疟瘼疗痨痫瘅癌疠愈癖疖症瘪痴痒疖癞癣瘾痈瘫癫发白百皂的皆皇皓皮皱盆盈益盏盐监盒盔盖盗盘盛盟尽监盘卢目盲直相盼盾省眉看真眠眨眩眶眷眼众着睁睐睡督睦睫睬睹瞄瞅眯瞌瞎瞑瞒瞧瞪瞬了瞰瞳瞻睑蒙瞿矗矛矜矢知矫短矮石砂砌砍研砖砗砚码砂炮破砸砾础硕砀确码碾磁磅磊磋磐确码磨磬矶磷磺礁础碍矿砺砾矾示礼社祈视祖神祥票祭禁禄禅祸福御禧礼祷秃秀私秋种科秒秘租秤秦秧秩积称移税程稍种称稿谷穗穆积颖稳获穴究穷空穿突窃窄窈窑窒窗窝窟穷窑窥窜窍窦窃立站竞竟章童竭端竞竹竺笔笋符笨第笔等筋笋筏筑筒答策筛筝筹签简算管箭箱篇筑篙筛篡笃筛篷篾篓簇箪简簧簪箫签帘簿篮筹籍笼签篱箩米类籽粉粒粗粘粮粹精糊糕糖粪糟糠粮糯团系纠纪约红纳纽纯纱纲纳纸级纷素纺索紧紫扎累细绅绍组终绊经结绕绘给绚绛络绝绞统丝绢绑绥经综绿维纲网缀彩纶绮绽绰绫绵紧绯绿绪线缎缓缔编缘纬缚县缝缩纵总绩繁绷缪缫织缮绕绘缴继缤续缠缨纤缆缸缺罐网罗罚罢骂羁羊美群羡义羽翁翅习翔翘翠翰翱翻翼耀老考者而耐耍耕耗耘耙耳耸耻耽聊圣聘聚闻联聪声耸职听聋肃肆肉肌肋肖肚肝肠股肢肥肩肯育肺肾肿胀胁胃胆背胎胖胚胜胞胡脉胫脱胀脾腋肾腐腕腥脑肿脚肠腹腺腻腾腿膀膏肤胶膜膝膨膳腻膪胆脓臂臃臆脸脐腊膑脏臣卧临自臭至致兴举旧舌舍舒舔舞舟航舰舱般舵船舰良艰色艳艺艾节芋芍芒芙芝芟苇药芦苏蕴苹蘑兰萝处虚虏号亏虫蚀蚁蚂蝉蛲虫蟹蝎蜡蛎蛊蚕蛮血行术街卫冲衡衣补表衫衬衰衷袋袍袖袜里装裕裘裙补装裤里制复裤裥袄袭衬袜西要覆见观规觅视览觉览角解触言订计讯讨训托记讹讶讼诀讷访设许诉诊注证评诅识诈诉词询试诗话该详夸誉志认诳誓诞诱语诚诫诬误诵诲说谁课谊调谄谅谈请诺谋谒谓誊谎谜谧谑谤谦讲谢谣谟谪谬谨证谭谱识证译议护誉读变让赞谷豆岂丰竖猪猫贝贞负财贡贫货贩贪贯责贮贯贰贵贬买贷费贴贻贸贺赂赁贿资贾贼赈赊宾赐赏赔贤卖贱赋质账赌赖赚购赛赘赠赞赢赡赃赎赣赤赦走赵赶趋趟跃趾跑距跟迹践踊踏践蹊踪跃躁踌跃跻踯踬身车轧轨军轩软较载辅轻辆辉辍辈轮辑输辐转辙轰辛辞办辨辩农迅迎近返还这进远违连迟迫述迷迹追退送适逃逆选逊透逐递途径逗这通逛逝逞速造逢连逮周进逸逼逾遁遂遇游运遍过遏遐遑道达违遥逊递远遣适遭遮迟遵迁选遗辽迈还迩边逻逦邑邓那邦邪邮邱邻郁郊郎郑邻酒配酌钉针钓钞钟钢钠钥钦钧钨钩钮钱钳钻钾铁铂铃铅铆铈铉铊铋铌铍铎铐铑铒铕夹铘锃锔锇铖锂铝铜铟铠铡铢铣铤铥铧铨铩铪铫铬铭铮铯铰铱铲铳铴铵银铷铸铹铺铻铼铽链铿销锁锂锄锅锆锇锈锉铝锌钡铤锋锓锔锘错锚锛锞锟锡锢锣锤锥锦锨锕锭键锯锰锱锲锳锘锵锶锷锸锹钟锻锼锾锹镀镁镂镃镆镇镈镉镊镌镍镎镏镐镑镒镓槟镖镗镘镙镛镜镝族旋镠镡镦镧谱镪铙铴镣铹镦钟镫镨锎锏镄镌镰镯镭铁铎铛镱铸鉴鉴矿铄鑢镳镥镧钥镵镶镊锣钻銮凿长门闪闭问闯闰闲间闷闸闹闺闻闽阀阁合阅阉阎阐阔阑阇板闱阔阕阖阙闯关阐辟阜队阳阴阵阶际陆陈降限陕院除陨险陪阴陈陵陶陷陆阳堤隅隆队隋隍阶隔陨隘隙际障隐邻随险隐隶只雄雅集雇雌双雏杂鸡离难雨雪云零雷电需震雾露霸霹雳青静非靠面革鞋巩鞠鞭韦韧韩音韵页顶顷项顺须顼颂预顽颁顿颇领颌颉颐头颊颔颈颓频颗题额颚颜颛愿颠类顾颤显风飙飞食饥饭饮饲饱饰饺饼饷养饵餐馁饿余肴馄饯馅馆馈馏馒馍饶饥首香马驭驮驯驰驱驳驴驵驶驷驸驹驻驼驾驿骀骁骂骄验骇骆骏骋骑骒骗骚驱骡蓦骜骠骢驱骁骄验惊驿骤驴骥骧骨体高发松胡斗闹郁鬼魁魂魅魔鱼鲁鲜鲤鲸鳄鸟鸣凤鸦鸭鸿鹅鹤鹰鹫鸾咸盐丽麦面麻黄点党鼓鼠鼻齐齿龄龙龟"
)
_T2S_TABLE = str.maketrans(
    {t: s for t, s in zip(_TRAD_CHARS, _SIMP_CHARS, strict=False) if t != s}
)


def canonicalize_asr_text(text: str) -> str:
    """Convert common Traditional Chinese characters to Simplified for fair CER comparison."""
    return str(text or "").translate(_T2S_TABLE).strip()


def _resample_to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == 16000:
        return audio.astype(np.float32, copy=False)
    g = math.gcd(16000, int(sample_rate))
    up = 16000 // g
    down = int(sample_rate) // g
    return resample_poly(audio, up, down).astype(np.float32, copy=False)


class WhisperAsrScorer:
    """Zero-FFmpeg ``transformers`` Whisper transcription helper (MIT)."""

    def __init__(
        self,
        model_id_or_path: str = "openai/whisper-small",
        *,
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_id_or_path)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id_or_path,
            dtype=self.dtype,
        ).to(self.device)
        self.model.eval()
        self._zh_prompt_ids = self.processor.get_prompt_ids(
            "以下是普通话简体中文句子。", return_tensors="pt"
        ).to(self.device)

    def transcribe(self, audio_path: Path, language: str = "mix") -> str:
        import torch

        wav, sr = read_audio_native_mono(audio_path)
        wav_16k = _resample_to_16k(wav, sr)
        inputs = self.processor(wav_16k, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device=self.device, dtype=self.dtype)

        gen_kwargs: dict[str, Any] = {"task": "transcribe"}
        lang = language.lower().strip()
        if lang == "zh":
            gen_kwargs["language"] = "chinese"
            gen_kwargs["prompt_ids"] = self._zh_prompt_ids
        elif lang == "en":
            gen_kwargs["language"] = "english"
        else:
            # For ZH-EN code-switching, guiding Simplified Chinese preserves English words too.
            gen_kwargs["language"] = "chinese"
            gen_kwargs["prompt_ids"] = self._zh_prompt_ids

        with torch.inference_mode():
            predicted_ids = self.model.generate(input_features, **gen_kwargs)
        raw_text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return canonicalize_asr_text(raw_text)


@dataclass(frozen=True)
class AsrScoreSummary:
    total_records: int
    scored_records: int
    reused_records: int
    missing_audio: int
    output_jsonl: str


def score_candidates_with_asr(
    candidates_jsonl: str | Path,
    output_jsonl: str | Path,
    *,
    asr_model: str = "openai/whisper-small",
    device: str = "auto",
    asr_fn: Callable[[Path, str], str] | None = None,
    overwrite: bool = False,
) -> AsrScoreSummary:
    """Populate ``asr_text`` for each candidate row in JSONL (with resume support)."""
    in_path = Path(candidates_jsonl)
    out_path = Path(output_jsonl)
    if not in_path.is_file():
        raise FileNotFoundError(f"Candidates JSONL not found: {in_path}")

    existing_asr: dict[str, str] = {}
    if not overwrite and out_path.is_file():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                if isinstance(row, dict) and row.get("id") and isinstance(row.get("asr_text"), str):
                    existing_asr[str(row["id"])] = row["asr_text"]

    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    scorer: WhisperAsrScorer | None = None
    scored = 0
    reused = 0
    missing = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as out_fh:
        for idx, row in enumerate(rows, start=1):
            rec_id = str(row.get("id") or f"row_{idx}")
            lang = str(row.get("language") or "mix")
            raw_audio = str(row.get("audio_path") or "")
            audio_path = resolve_audio_path(raw_audio, in_path.parent)

            if not overwrite and isinstance(row.get("asr_text"), str) and row["asr_text"].strip():
                row["asr_text"] = canonicalize_asr_text(row["asr_text"])
                reused += 1
            elif not overwrite and rec_id in existing_asr and existing_asr[rec_id].strip():
                row["asr_text"] = canonicalize_asr_text(existing_asr[rec_id])
                reused += 1
            elif not audio_path.is_file():
                missing += 1
                row["asr_text"] = ""
            else:
                if asr_fn is not None:
                    hyp = canonicalize_asr_text(asr_fn(audio_path, lang))
                else:
                    if scorer is None:
                        print(
                            f"[asr_scorer] Loading Whisper model '{asr_model}' on {device}...",
                            file=sys.stderr,
                            flush=True,
                        )
                        scorer = WhisperAsrScorer(asr_model, device=device)
                    hyp = scorer.transcribe(audio_path, lang)
                row["asr_text"] = hyp
                scored += 1

            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if idx % 20 == 0 or idx == len(rows):
                print(
                    f"[asr_scorer] Progress {idx}/{len(rows)} "
                    f"(scored={scored}, reused={reused}, missing={missing})",
                    file=sys.stderr,
                    flush=True,
                )

    return AsrScoreSummary(
        total_records=len(rows),
        scored_records=scored,
        reused_records=reused,
        missing_audio=missing,
        output_jsonl=str(out_path),
    )
