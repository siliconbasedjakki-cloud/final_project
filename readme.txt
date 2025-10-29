
README — The journey of learning computer science in USYD（camera mini game）

This is a mini-game based on OpenCV + MediaPipe. It detects the position of the human face through the camera, pastes one's own avatar onto the campus map, moves flexibly during the countdown, avoids "programming errors", collects "books" to restore health points, and if encountering the "tutor" character, the movement will be temporarily paused. As long as you persist until the countdown ends, you can win; but if your health points are exhausted, the challenge will fail. The game is compatible with macOS, Windows and Linux systems.

------

## Core Gameplay

-** Movement method **: Keep your face within the camera frame. The program will paste your photo (resources/my_photo) onto the area where the detected face is located. 

-** Obstacles **
	- "ErrorBall": Touching it will deduct 1 life point. 
	- "Book": Touching it will increase life.
	- "Tutor": This effect causes the player to temporarily "pause", maintaining several seconds. 

-** Winning and Losing Conditions **
	- "Victory": Persist until 100 seconds.
	- "Failure": Life drops to zero. 

-** Operation **
	- Click the button on the start screen or press Enter to begin. 
	- During the game, pressing the R key allows you to restart from the main menu. 

------

## Directory Structure

final_project/
├─ myGame.py                 # main program
├─ blaze_face_short_range.tflite
└─ resources/
   ├─ start.jpg               # Background image for the start interface
   ├─ USYD_map_2D.png         # Base map image for the game
   ├─ win.png                 # Victory poster
   ├─ lose.png                # Loss poster
   ├─ heart.png               # Heart-shaped icon
   ├─ my_photo/               # My photo picture
   │   └─ me.png
   ├─ error_img/              # Error bubble material
   │   └─ err1.png ... err5.png
   └─ school/
      ├─ book.png             # Book picture
      └─ teacher.png          # Tutor photo

------

## Running Environment and Installation

-** python version **: 3.11
- Install opencv.
- Install numpy pillow mediapipe.
- Place the "blaze_face_short_range.tflite" in the root directory of the project.

------

## Key Configurable Points

-** Difficulty and generation rhythm **
	- genTime = [5, 20, 40]: Segmented generation time points (in seconds).
	- gm = [0, 2, 2]: The number of balloons generated per second in each time period.(approximate value; actually triggered per second in the ball_manager() function) 
	- GameManager(2): Initial health value (currently 2) 

-** Resource size **
	- Resources(dsize=120, tsize=50, ssize=60)
		- dsize: Baseline size of the avatar image. 
		- tsize: Error reference size of the image. 
		- ssize: The standard size for books / tutors items.
	- The code will scale according to the longest side while maintaining the aspect ratio.

-** Camera and Resolution **
	- videostream = 0: Use the default camera.
	- The program will read the original resolution of the camera. If it is too small, it will be enlarged by a factor of 2 to enhance the experience. 

-** Font **
	- GameUI.FONT_CANDIDATES already includes common font candidates for macOS, Windows, and Linux. 
	-If you need to customize, please add the corresponding font path to this list (bold/normal marked with True/False).

------

## Code Structure Overview 

--** GameUI **: Start screen, button drawing, font loading.
--** detUtils **: MediaPipe Face Detection (IoU + Distance Strategy Stable Tracking Box Selection). 
--** Resources **: Resource loading, Alpha-blended PNG compositing, uniform scaling, loading of maps/victory/loss graphics/start screens. 
--** Skill / Book / Tutor / ErrorBall **: Buff/Debuff mechanism (boost, lock, reduce life).
--** Game Manager **: Health Points and Skill Playback Scheduling.
--** Ball **: Obstacle (Movement, Boundary Reflection, Mask Collision Detection with Player Avatar).
--**Main loop **: Capture frame from camera → Face detection → Apply headshot texture to map → Generate and update balloon → Collision detection → UI → Determine victory or defeat.

------

## Control and Interaction

-** Start Screen ** 
	- Click the left mouse button on "TAP TO START". 
	- Or press Enter to start.

-** In the game **
	- Keep your face within the frame.
	- The settlement page starts over with R. 

------

## Quick Checklist

- Install opencv, numpy, pillow, mediapipe.
- "blaze_face_short_range.tflite" should be placed in the root directory of the project. 
- The "resources/" directory and the required PNG files are all ready.
- The camera is available and authorized. 
- Run: python final_project/myGame.py







