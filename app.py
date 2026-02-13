import torch
import pygame
import numpy as np
import cv2

from model import CNN

def load_model(weights_path="mnist_CNN.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, device

def process_drawing(screen):
    surface = pygame.surfarray.array3d(screen)

    gray = np.dot(surface[..., :3], [0.2989, 0.587, 0.114])
    gray = np.transpose(gray, (1, 0))  # match MNIST orientation

    # IMPORTANT: only crop the drawing area (otherwise text area can mess predictions)
    # screen is (window_size, window_size+50). We want top window_size pixels.
    window_size = 280
    gray = gray[:window_size, :window_size]

    gray = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32) / 255.0
    gray = (gray - 0.5) / 0.5  # Normalize to [-1, 1]

    tensor = torch.tensor(gray, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1,1,28,28]
    return tensor

def predict_digit(model, device, screen):
    image = process_drawing(screen).to(device)
    with torch.no_grad():
        output = model(image)
        _, pred = torch.max(output, 1)
    return pred.item()

def draw_digit():
    model, device = load_model("mnist_CNN.pth")

    pygame.init()
    window_size = 280
    display_height = window_size + 50
    screen = pygame.display.set_mode((window_size, display_height))
    pygame.display.set_caption("Draw Digit")

    clock = pygame.time.Clock()
    drawing = False
    prediction = None

    font = pygame.font.Font(None, 36)
    screen.fill((0, 0, 0))

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return

            if event.type == pygame.MOUSEBUTTONDOWN:
                drawing = True

            if event.type == pygame.MOUSEBUTTONUP:
                drawing = False
                prediction = predict_digit(model, device, screen)

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_c:
                    screen.fill((0, 0, 0))
                    prediction = None

            if event.type == pygame.MOUSEMOTION and drawing:
                pygame.draw.circle(screen, (255, 255, 255), event.pos, 8)

        # Clear bottom bar then redraw text (prevents ghosting)
        pygame.draw.rect(screen, (0, 0, 0), (0, window_size, window_size, 50))

        if prediction is not None:
            text = font.render(f"Prediction: {prediction}", True, (0, 255, 0))
            screen.blit(text, (10, window_size + 10))

        pygame.display.flip()
        clock.tick(60)

if __name__ == "__main__":
    draw_digit()
