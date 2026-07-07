import cv2
import mediapipe as mp
mp_hands=mp.solutions.hands
hands=mp_hands.Hands(min_detection_confidence=0.7,min_tracking_confidence=0.7)
draw=mp.solutions.drawing_utils
cap=cv2.VideoCapture(0)
tips=[4,8,12,16,20]
pips=[2,6,10,14,18]

def gesture(hand):
    lm=hand.landmark
    fingers=sum(lm[t].y<lm[p].y for t,p in zip(tips[1:],pips[1:]))
    fingers+=abs(lm[4].x-lm[2].x)>0.04
    if fingers>=4:
        return "Open"
    if fingers<=1:
        return "Closed Fist"
    return "Partial"
while cap.isOpened():
    ok,frame=cap.read()
    if not ok:
        break
    frame=cv2.flip(frame,1)
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result=hands.process(rgb)
    text="No Hand"


    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            draw.draw_landmarks(
                frame,hand,mp_hands.HAND_CONNECTIONS
            )
            text=gesture(hand)
    cv2.putText(
        frame,text,(20,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2
    )
    cv2.imshow("Hand Gesture Detection",frame)
    if cv2.waitKey(1) &0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
