import cv2
import numpy as np
import time
import random
import math
import copy
import glob
from PIL import Image, ImageDraw, ImageFont
import argparse
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


GAME_NAME = "The journey of learning computer science in USYD"

currentTime = 0    # current seconds
lastTime = -1.    # seconds processed last time
genTime = [5, 20, 40]    # switching time point(seconds)
currentIndex = 0    # which stage of gm/genTime is currently in progress
gm = [0, 2, 2]    # the number of balls generated per second at each stage
W = 0    # frame width
H = 0    #  frame height
showimg = None   # current display frame
checkimg = None   # collision detection with the ball
balls = []
scale = 2    # camera resolution magnification factor
llock = False    # whether in a state of "being suspended by the teacher"
level = 1

# start interface and general UI drawing(buttons, prompts, fonts)
class GameUI:
    WHITE = (255, 255, 255, 255)
    WHITE_A80 = (255, 255, 255, 204)
    DARK  = (35, 44, 60, 255)
    ORANGE = (255, 180, 90, 255)

    FONT_CANDIDATES = [
        # macOS
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", True),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", False),
        ("/System/Library/Fonts/Supplemental/Helvetica.ttc", False),
        # Windows
        ("C:/Windows/Fonts/arialbd.ttf", True),
        ("C:/Windows/Fonts/arial.ttf", False),
        ("C:/Windows/Fonts/segoeuib.ttf", True),
        ("C:/Windows/Fonts/segoeui.ttf", False),
        # Linux
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", True),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", False),
    ]

    def __init__(self,
                 button_text = "TAP TO START",
                 hint_text = "PRESS R TO RESTART",
                 theme = None):
        if theme:
            for k, v in theme.items():
                setattr(self, k, v)
        self.button_text = button_text
        self.hint_text = hint_text

    def load_font(self, size, bold = False):
        for path, is_bold in self.FONT_CANDIDATES:
            try:
                if bold and not is_bold:
                    continue
                return ImageFont.truetype(path, size = size)
            except Exception:
                continue
        return ImageFont.load_default()

    def draw_pill_button(self, pimg, center, size, text = None, font = None):
        cx, cy = center
        w, h = size
        radius = h // 2
        x0, y0 = cx - w//2, cy - h//2
        x1, y1 = cx + w//2, cy + h//2
        draw = ImageDraw.Draw(pimg, "RGBA")

        shadow = Image.new("RGBA", pimg.size, (0, 0, 0, 0))
        ImageDraw.Draw(shadow).rounded_rectangle(
            [x0 + 3, y0 + 5, x1 + 3, y1 + 5], radius = radius, fill = (0, 0, 0, 90)
        )
        pimg.alpha_composite(shadow)
        
        draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=self.ORANGE)
        
        text = text or self.button_text
        font = font or self.load_font(size = max(22, pimg.size[1]//20), bold = True)
        tw, th = draw.textbbox((0,0), text, font = font)[2:]
        tx, ty = cx - tw//2, cy - th//2 - 2
        draw.text((tx, ty+2), text, font = font, fill = (0, 0, 0, 70))
        draw.text((tx, ty), text, font = font, fill = self.WHITE)

    def draw_pause_badge(self, pimg, center, r):
        cx, cy = center
        draw = ImageDraw.Draw(pimg, "RGBA")
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill = self.WHITE_A80)
        bar_w = max(2, r//4)
        gap = bar_w
        for dx in (-gap, +gap):
            draw.rectangle(
                [cx+dx-bar_w//2, cy-r//2, cx+dx+bar_w//2, cy+r//2],
                fill = self.DARK
            )

    def draw_small_hint(self, pimg, text = None):
        W, H = pimg.size
        draw = ImageDraw.Draw(pimg, "RGBA")
        fnt = self.load_font(size = max(14, H//40), bold=False)
        text = text or self.hint_text
        bbox = draw.textbbox((0, 0), text, font = fnt)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x, y = 32, H - th - 28
        draw.text((x + 1, y + 1), text, font = fnt, fill=(0, 0, 0, 90))
        draw.text((x, y), text, font = fnt, fill = self.WHITE)

    def render_start_screen(self, bg_bgr):
        if bg_bgr.shape[2] == 3:
            pimg = Image.fromarray(bg_bgr[:, :, ::-1]).convert("RGBA")
        else:
            pimg = Image.fromarray(bg_bgr).convert("RGBA")

        Wp, Hp = pimg.size
    
        self.draw_pill_button(
            pimg,
            center=(Wp//2, int(Hp * 0.72)),
            size=(int(Wp * 0.34), int(Hp * 0.11)),
        )
        self.draw_small_hint(pimg)

        out = np.array(pimg)[..., :3][:, :, ::-1]
        return out

ui = GameUI()

# mediaPipe face detection + simple tracking
class detUtils():
    def __init__(self):
        super(detUtils, self).__init__()
        self.lastres = None
        self.base_options = python.BaseOptions(model_asset_path='blaze_face_short_range.tflite')
        self.options = vision.FaceDetectorOptions(base_options=self.base_options)
        self.detector = vision.FaceDetector.create_from_options(self.options)
    
    def distance(self, a, b):
        return math.sqrt(math.pow(a[0]-b[0], 2) + math.pow(a[1]-b[1], 2))

    def iou(self, bbox1, bbox2):
        b1left = bbox1['left']
        b1right = bbox1['right']
        b1top = bbox1['top']
        b1bottom = bbox1['bottom']

        b2left = bbox2['left']
        b2right = bbox2['right']
        b2top = bbox2['top']
        b2bottom = bbox2['bottom']

        area1 = (b1bottom - b1top) * (b1right - b1left)
        area2 = (b2bottom - b2top) * (b2right - b2left)

        w = min(b1right, b2right) - max(b1left, b2left)
        h = min(b1bottom, b2bottom) - max(b1top, b2top)

        dis = self.distance([(b1left+b1right)/2, (b1bottom+b1top)/2],[(b2left+b2right)/2, (b2bottom+b2top)/2])

        if w <= 0 or h <= 0:
            return 0, dis
        
        iou = w * h / (area1 + area2 - w * h)
        return iou, dis


    def dodet(self, frame):
        mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.detector.detect(mp_frame)
        detections = result.detections

        if not detections:
            return None, None

        h, w = frame.shape[:2]
        result_list = []
        for det in detections:
            rb = det.bounding_box
            left   = int(rb.origin_x)
            top    = int(rb.origin_y)
            right  = int(rb.origin_x + rb.width)
            bottom = int(rb.origin_y + rb.height)

            left   = max(0, min(left,   w - 1))
            right  = max(0, min(right,  w - 1))
            top    = max(0, min(top,    h - 1))
            bottom = max(0, min(bottom, h - 1))

            if right <= left or bottom <= top:
                continue

            result_list.append({'left': left, 'top': top, 'right': right, 'bottom': bottom})

        if len(result_list) == 0:
            return None, None

        if len(result_list) > 1:
            if self.lastres is not None:
                maxiou = -float('inf')
                maxi = 0
                mind = float('inf')
                mini = 0
                for index in range(len(result_list)):
                    tiou, td = self.iou(self.lastres, result_list[index])
                    if tiou > maxiou:
                        maxi = index
                        maxiou = tiou
                    if td < mind:
                        mind = td
                        mini = index
                if maxiou == 0:
                    self.lastres = result_list[mini]
                    return result_list[mini], result_list
                else:
                    self.lastres = result_list[maxi]
                    return result_list[maxi], result_list
            else:
                self.lastres = result_list[0]
                return result_list[0], result_list
        else:
            self.lastres = result_list[0]
            return result_list[0], result_list

# load and zoom images; provide maps, win-loss records, start screens, etc.
class Resources():
    def __init__(self, dsize, tsize, ssize):
        self.dsize = dsize
        self.tsize = tsize
        self.ssize = ssize
        self.init()

    def init(self):
        dfiles = glob.glob("resources/my_photo/*.png")
        tfiles = glob.glob("resources/error_img/*.png")
        dimgs = []
        timgs = []
        self.dimgs = [self.pngmergealpha(df, self.dsize*0.75) for df in dfiles]
        self.timgs = [self.pngmergealpha(tf, self.tsize*2) for tf in tfiles]

        self.heart = self.pngmergealpha("resources/heart.png", 50)
        self.heartmask = np.zeros_like(self.heart)
        self.heartmask[self.heart > 0] = 1

        self.book, self.balloonmask = self.pngmergealpha("resources/school/book.png", self.ssize, True)
        self.teacher, self.lockmask = self.pngmergealpha("resources/school/teacher.png", self.ssize, True)
        self.calculate()

    def getheart(self):
        return self.heart, self.heartmask

    def gethw(self):
        return self.h, self.w

    def get_error_img(self):
        return self.timgs[random.randint(0, len(self.timgs)-1)]

    def get_photo_img(self):
        return self.dimgs[random.randint(0, len(self.dimgs)-1)]

    def getbook(self):
        return self.book

    def getballoonmask(self):
        return self.balloonmask

    def getteacher(self):
        return self.teacher

    def getlockmask(self):
        return self.lockmask

    def getwin(self):
        return "resources/win.png"

    def getlose(self):
        return "resources/lose.png"

    def resize(self, img, size):
        h, w = img.shape[:2]
        ml = max(h, w)
        t = ml / size
        return cv2.resize(img, (int(w / t), int(h / t)))

    def pngmergealpha(self, imgpath, dsize, needmask = False):
        img = cv2.imread(imgpath, cv2.IMREAD_UNCHANGED)
        rimg = self.resize(img, dsize)
        mask = rimg[:,:,3]
        mask[mask > 0] = 1
        rimg = rimg[:,:,:-1]
        if needmask:
            mask3 = np.repeat(mask[:,:,np.newaxis], 3, 2)
            return rimg * mask3, mask
        else:
            return rimg * np.repeat(mask[:,:,np.newaxis], 3, 2)

    def loadRes(self, res, H, W):
        if res == "win":
            imgPath = self.getwin()
        elif res == "lose":
            imgPath = self.getlose()
        img = cv2.imread(imgPath)
        return cv2.resize(img, (W, H))

    def getstart(self):
        return "resources/start.jpg"

    def loadStart(self, H, W):
        img = cv2.imread(self.getstart())
        if img is None:
            return np.zeros((H, W, 3), dtype=np.uint8)
        return cv2.resize(img, (W, H))

    def calculate(self):
        self.h = 0
        self.w = 0
        tlist = self.timgs + self.dimgs
        tlist.append(self.book)
        tlist.append(self.teacher)
        for img in tlist:
            th, tw = img.shape[:2]
            if th > self.h:
                self.h = th
            if tw > self.w:
                self.w = tw

    def loadMap(self, H, W):
        mapp = cv2.imread("resources/USYD_map_2D.png")
        return cv2.resize(mapp, (W, H))


def cv2ImgAddText(img, text, left, top, textColor=(255, 0, 0), textSize=50):
    if (isinstance(img, np.ndarray)):
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    draw = ImageDraw.Draw(img)

    '''
    * The :file:`fonts/` directory on Windows,
    * :file:`/Library/Fonts/`, :file:`/System/Library/Fonts/`
    and :file:`~/Library/Fonts/` on macOS.
    * :file:`~/.local/share/fonts`, :file:`/usr/local/share/fonts`,
    and :file:`/usr/share/fonts` on Linux; or those specified by
    the ``XDG_DATA_HOME`` and ``XDG_DATA_DIRS`` environment variables
    for user-installed and system-wide fonts, respectively.
    '''
    fontStyle = ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Arial.ttf", textSize, encoding="utf-8")

    draw.text((left+1, top+1), text, (0, 0, 0), font=fontStyle)
    draw.text((left, top), text, textColor, font=fontStyle)

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

def getPIXEL(x, y, w, h):
    x = int(x)
    y = int(y)
    w = int(w)
    h = int(h)
    t = y - h if y - h > 0 else 0
    l = x - w if x - w > 0 else 0
    b = y + h if y + h < H else H - 1
    r = x + w if x + w < W else W - 1
    t = min(t, H - 1)
    l = min(l, W - 1)
    tt = 0 if y - h > 0 else h - y
    tl = 0 if x - w > 0 else w - x
    tb = 2 * h if y + h < H else h - y + H - 1
    tr = 2 * w if x + w < W else w - x + W - 1
    return int(t), int(l), int(b), int(r), int(tt), int(tl), int(tb), int(tr)

# the start and end of adding and subtracting lives
class Skill():
    def __init__(self, interval, gm):
        self.stime = 0
        self.interval = interval
        self.gm = gm
        self.finish = False

    def trigger(self):
        self.stime = time.time()
        self.play()

    def play(self):
        pass

class Book(Skill):
    def __init__(self, interval, gm):
        super(Book, self).__init__(interval, gm)

    def play(self):
        if self.finish is False:
            self.gm.glive()
            if np.floor(time.time() - self.stime) >= self.interval:
                self.finish = True

class Teacher(Skill):
    def __init__(self, interval, gm):
        super(Teacher, self).__init__(interval, gm)

    def play(self):
        global llock
        if self.finish is False:
            llock = True
            if np.floor(time.time() - self.stime) >= self.interval:
                self.finish = True
                llock = False

class ErrorBall(Skill):
    def __init__(self,interval, gm):
        super(ErrorBall, self).__init__(interval, gm)

    def play(self):
        if self.finish is False:
            self.gm.nlive()
            if np.floor(time.time() - self.stime) >= self.interval:
                self.finish = True
# responsible for "life" and "active skills"
class GameManager():
    def __init__(self, lives):
        super(GameManager, self).__init__()
        self.lives = lives
        self.skill = []

    def nlive(self):
        self.lives -= 1
    
    def glive(self):
        self.lives += 1

    def appendskill(self, skill):
        self.skill.append(skill)

    def play(self):
        if len(self.skill) > 0:
            for s in self.skill[:]:
                if s.finish:
                    self.skill.remove(s)
                else:
                    s.play()
# obstacles, it can move, bounce off walls, and trigger the corresponding skill when hitting the player.
class Ball():
    x = None
    y = None
    speed_x = None
    speed_y = None

    def __init__(self, x, y, speed_x, speed_y, img, skill, mask=None):
        self.x = x
        self.y = y
        self.speed_x = speed_x
        self.speed_y = speed_y
        self.img = img
        if mask is None:
            self.mask = np.zeros_like(img)
            self.mask[img > 0] = 1
        else:
            self.mask = np.repeat(mask[:,:,np.newaxis], 3, 2)
        self.h, self.w = img.shape[:2]
        self.skill = skill

    def move(self, screen, checkimg):
        global GM
        global llock
        if not llock:
            self.x += self.speed_x
            self.y += self.speed_y
        
            if self.x > W - self.w/2 or self.x < self.w/2:
                self.speed_x = -self.speed_x

            if self.y > H - self.h/2 or self.y < self.h/2:
                self.speed_y = -self.speed_y

        t, l, b, r, tt, tl, tb, tr = getPIXEL(self.x, self.y, self.w/2, self.h/2)

        ctimg = checkimg[t:b,l:r]
        if np.sum(ctimg[self.mask[tt:tb,tl:tr]>0]) > 0:
            self.skill.trigger()
            if self.skill.finish is False:
                GM.appendskill(self.skill)
            return True
        else:
            screen[t:b,l:r] = screen[t:b,l:r] * (1 - self.mask[tt:tb,tl:tr]) +  self.mask[tt:tb,tl:tr] * self.img[tt:tb,tl:tr]
            return False

def randomXY(h, w):
    x = 0
    y = 0
    while x < w/2 or x > W-w/2-1:
        x = random.randint(0, W-1)
    while y < h/2 or y > H-h/2-1:
        y = random.randint(0, H-1)
    return x, y

def inseg(x, y, w,h):
    global checkimg
    if checkimg is None:
        return False
    else:
        t,l,b,r,_,_,_,_ = getPIXEL(x, y, w+200,h+200)
        if np.sum(checkimg[t:b,l:r]) > 0:
            return True
        else:
            return False

GM = GameManager(5/level)
RES = Resources(120, 50, 60)

def create_ball():
    global GM
    global level
    h,w = RES.gethw()
    
    speed = level if level > 5 else 5

    speed_x = 0
    speed_y = 0
    while speed_x == 0 or speed_y == 0:
        speed_x = random.randint(-speed, speed)
        speed_y = random.randint(-speed, speed)

    x, y = randomXY(h+20, w+20)
    if inseg(x,y,w/2,h/2):
        x, y = randomXY(h+5, w+5)

    ratio = random.randint(1, 100)
    if ratio < 13:
        ratio = random.randint(1, 100)
        if ratio < 30: 
            b = Ball(x, y, speed_x, speed_y, RES.getbook(), Book(0, GM), RES.getballoonmask())
        else:
            b = Ball(x, y, speed_x, speed_y, RES.getteacher(), Teacher(random.randint(1,10), GM), RES.getlockmask())
    else:
        b = Ball(x, y, speed_x, speed_y, RES.get_error_img(), ErrorBall(0, GM))
    balls.append(b) 

def ball_manager():
    global showimg
    global checkimg
    global currentIndex
    global currentTime
    global lastTime
    global gm
    global genTime
    global GM
    if currentTime != lastTime:
        if currentIndex < len(gm):
            if currentTime < genTime[currentIndex]:
                for i in range(gm[currentIndex]):
                    create_ball()
            else:
                currentIndex += 1
                if currentIndex >= len(gm):
                    currentIndex = len(gm) - 1
        
        lastTime = currentTime

    for b in balls:
        if b.move(showimg, checkimg):
            balls.remove(b)
    if GM.lives <= 0:
        return True
    return False

def drawUI(canvas, time, heart, mask):
    startx = 0
    canvas = cv2ImgAddText(canvas, "HP: ", startx, 10)
    startx += 75
    h, w = heart.shape[:2]
    if GM.lives == 0:
        canvas = cv2ImgAddText(canvas, "0 ", startx, 10)
    else:
        for l in range(GM.lives):
            canvas[10:10+h,startx:startx+w] = canvas[10:10+h,startx:startx+w] * (1-mask) + mask * heart
            startx += (w + 5)
    startx += 15
    canvas = cv2ImgAddText(canvas, "Time: %.2f" %time, startx, 10)
    return canvas

def main(args):
    global showimg
    global H
    global W
    global currentTime
    global startTime
    global balls
    global currentIndex
    global checkimg
    global GM
    global level

    level = args.level
    restart = True
    du = detUtils()
    videostream = 0
    cap = cv2.VideoCapture(videostream)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if max(H, W) < 1000:
        H, W = H * scale, W * scale
    showimgt = RES.loadMap(H, W)
    heartimg, heartmask = RES.getheart()
    ret, frame = cap.read()
    show_start_screen(H, W)
    while restart:
        restart = False
        lastTime = -1
        showimg = None
        checkimg = None
        currentIndex = 0
        balls = []
        startTime = time.time()
        lastres = None
        llt = 0
        GM = GameManager(2)
        tdimg = RES.get_photo_img()
        while True:
            
            ret, frame = cap.read()
            if videostream == 0:
                frame = cv2.flip(frame, 1)

            cv2.imshow("self", frame)

            if ret == True:

                frame = cv2.resize(frame, (W, H))
                currentTime = math.floor(time.time() - startTime)
                
                if currentTime % 4 == 0 and currentTime != llt:
                    tdimg = RES.get_photo_img()
                    llt = currentTime
                dimg = copy.deepcopy(tdimg)
                
                h,w = dimg.shape[:2]
                
                detres, ress = du.dodet(frame)
                GM.play()
                if detres is not None:                    
                    lastres = detres

                    showimg = copy.deepcopy(showimgt)

                    checkimg = np.zeros_like(frame)
                    top = detres['top']
                    right = detres['right']
                    left = detres['left']
                    bottom = detres['bottom']

                    t, l, b, r, tt, tl, tb, tr = getPIXEL((right+left)/2, (top+bottom)/2, w/2,h/2)
                    
                    dimg = dimg[tt:tb,tl:tr]
                    mask = np.zeros_like(dimg)
                    mask[dimg>0] = 1

                    showimg[t:b,l:r] = showimg[t:b,l:r] * (1 - mask) + dimg
                    showimg = showimg.astype(np.uint8)
                    checkimg[t:b,l:r] = checkimg[t:b,l:r] + mask
                    if r < 0 or b < 0 or t >= H or l >= W:
                        gameover = True
                    else:
                        gameover = False
                    if not gameover:
                        gameover = ball_manager()
                    showimg = showimg.astype(np.uint8)
                    
                    showimg = drawUI(showimg, 100 - (time.time() - startTime), heartimg, heartmask)
                    if gameover:
                        loseimg = RES.loadRes("lose", H, W)
                        time_remain = max(0.0, 100 - (time.time() - startTime))
                        time_text = " Time to win: %.2f s" % time_remain
                        font_size = max(24, int(H * 0.08))
                        text_x = int(W * 0.25)
                        text_y = int(H * 0.72)
                        loseimg = cv2ImgAddText(loseimg, time_text, text_x, text_y, textColor=(255, 255, 255), textSize=font_size)
                        cv2.imshow('Game', loseimg)
                        if cv2.waitKey(0) == ord('r'):
                            restart = True
                        break
                    else:
                        cv2.imshow('Game', showimg)
                        cv2.waitKey(1)
                else:
                    if lastres is None:
                        if showimg is None:
                            showimg = copy.deepcopy(showimgt)
                        showimg = showimg = cv2ImgAddText(showimg, "Keep your face in camera", 0, int(H/2))
                        cv2.imshow('Game', showimg)
                        if cv2.waitKey(0) == ord('r'):
                            restart = True
                        break
                    else:
                        detres = lastres
                        showimg = copy.deepcopy(showimgt)
                        checkimg = np.zeros_like(frame)
                        top = detres['top']
                        right = detres['right']
                        left = detres['left']
                        bottom = detres['bottom']
                        
                        t, l, b, r, tt, tl, tb, tr = getPIXEL((right+left)/2, (top+bottom)/2, w/2,h/2)
                        
                        dimg = dimg[tt:tb,tl:tr]
                        mask = np.zeros_like(dimg)
                        mask[dimg>0] = 1
                        showimg[t:b,l:r] = showimg[t:b,l:r] * (1 - mask) + dimg
                        showimg = showimg.astype(np.uint8)
                        checkimg[t:b,l:r] = checkimg[t:b,l:r] + mask
                        
                        gameover = ball_manager()
                        showimg = showimg.astype(np.uint8)
                        
                        showimg = drawUI(showimg, 100 - (time.time() - startTime), heartimg, heartmask)
                        if gameover:
                            loseimg = RES.loadRes("lose", H, W)
                            time_remain = max(0.0, 100 - (time.time() - startTime))
                            time_text = "Time to win: %.2f s" % time_remain
                            font_size = max(24, int(H * 0.08))
                            text_x = int(W * 0.25)
                            text_y = int(H * 0.72)
                            loseimg = cv2ImgAddText(loseimg, time_text, text_x, text_y, textColor=(255, 255, 255), textSize=font_size)
                            cv2.imshow('Game', loseimg)
                            if cv2.waitKey(0) == ord('r'):
                                restart = True
                            break
                        else:
                            cv2.imshow('Game', showimg)
                            cv2.waitKey(1)
            else:
                if showimg is None:
                    showimg = copy.deepcopy(showimgt)
                showimg = cv2ImgAddText(showimg, "Check your camera!", 0, int(H/2))
                cv2.imshow('Game', showimg)
                if cv2.waitKey(0) == ord('r'):
                    restart = True
                break

            if time.time() - startTime > 100:
                winimg = RES.loadRes("win", H, W)
                cv2.imshow('Game', winimg)
                if cv2.waitKey(0) == ord('r'):
                    restart = True
                break

    cv2.destroyAllWindows()
    cap.release()


def show_start_screen(H, W):
    bg = RES.loadStart(H, W) 
    frame = ui.render_start_screen(bg) 

    cv2.namedWindow('Game', cv2.WINDOW_AUTOSIZE)
    cv2.imshow('Game', frame)

    started = False
    click_xy = [-1, -1]

    def _on_mouse(event, x, y, flags, param):
        nonlocal started
        if event == cv2.EVENT_LBUTTONDOWN:
            started = True

    cv2.setMouseCallback('Game', _on_mouse)

    while True:
        k = cv2.waitKey(16) & 0xFF
        if k in (ord(' '), 13): 
            break
        if started:
            break
        if k in (27, ord('q')): 
            cv2.destroyAllWindows()
            raise SystemExit
        cv2.imshow('Game', frame)

    return frame
    



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, default=1)
    args = parser.parse_args()
    main(args)