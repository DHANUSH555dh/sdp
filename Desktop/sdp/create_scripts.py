import os, textwrap

base = "germinoma_ldm/scripts"

def write(name, code):
    path = os.path.join(base, name)
    with open(path, "w") as f:
        f.write(textwrap.dedent(code))
    print("Created:", name)

# ---------------- preprocess.py ----------------
write("preprocess.py", """
import os, cv2, numpy as np
inp="../data/raw/"
out="../data/processed/"
os.makedirs(out,exist_ok=True)

for f in os.listdir(inp):
    img=cv2.imread(inp+f,cv2.IMREAD_GRAYSCALE)
    img=(img-img.min())/(img.max()-img.min()+1e-8)
    img=cv2.resize(img,(256,256))
    cv2.imwrite(out+f,(img*255).astype("uint8"))
print("Preprocessing done")
""")

# ---------------- augment.py ----------------
write("augment.py", """
import os, cv2, numpy as np
inp="../data/processed/"
out="../data/augmented/"
os.makedirs(out,exist_ok=True)

for f in os.listdir(inp):
    img=cv2.imread(inp+f,0)
    for i in range(10):
        angle=np.random.uniform(-8,8)
        M=cv2.getRotationMatrix2D((128,128),angle,1)
        aug=cv2.warpAffine(img,M,(256,256))
        cv2.imwrite(f"{out}{f}_{i}.png",aug)
print("Augmentation done")
""")

# ---------------- autoencoder ----------------
write("train_autoencoder.py", """
import torch, os
import torch.nn as nn
from torchvision import transforms
from PIL import Image

device="cuda" if torch.cuda.is_available() else "cpu"

class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv2d(1,32,4,2,1), nn.ReLU(),
            nn.Conv2d(32,64,4,2,1), nn.ReLU(),
            nn.Conv2d(64,128,4,2,1), nn.ReLU()
        )
        self.decoder=nn.Sequential(
            nn.ConvTranspose2d(128,64,4,2,1), nn.ReLU(),
            nn.ConvTranspose2d(64,32,4,2,1), nn.ReLU(),
            nn.ConvTranspose2d(32,1,4,2,1), nn.Sigmoid()
        )
    def forward(self,x): return self.decoder(self.encoder(x))

model=AE().to(device)
opt=torch.optim.Adam(model.parameters(),lr=1e-3)
loss_fn=nn.MSELoss()

transform=transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((256,256)),
    transforms.ToTensor()
])

data=[]
for f in os.listdir("../data/augmented/"):
    img=Image.open("../data/augmented/"+f)
    data.append(transform(img))
data=torch.stack(data).to(device)

for e in range(50):
    out=model(data)
    loss=loss_fn(out,data)
    opt.zero_grad(); loss.backward(); opt.step()
    print("epoch",e,"loss",loss.item())

torch.save(model.state_dict(),"../models/autoencoder.pth")
print("Autoencoder trained")
""")

# ---------------- create_latents ----------------
write("create_latents.py", """
import torch, os
from train_autoencoder import AE
from PIL import Image
from torchvision import transforms

device="cuda" if torch.cuda.is_available() else "cpu"
model=AE().to(device)
model.load_state_dict(torch.load("../models/autoencoder.pth"))
model.eval()

encoder=model.encoder
tf=transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((256,256)),
    transforms.ToTensor()
])

os.makedirs("../data/latents/",exist_ok=True)

for f in os.listdir("../data/augmented/"):
    img=Image.open("../data/augmented/"+f)
    x=tf(img).unsqueeze(0).to(device)
    z=encoder(x)
    torch.save(z,f"../data/latents/{f}.pt")
print("Latents created")
""")

# ---------------- diffusion ----------------
write("train_diffusion.py", """
import torch, os
import torch.nn as nn

device="cuda" if torch.cuda.is_available() else "cpu"

class Diff(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(128,128,3,1,1), nn.ReLU(),
            nn.Conv2d(128,128,3,1,1)
        )
    def forward(self,x,t=None): return self.net(x)

model=Diff().to(device)
opt=torch.optim.Adam(model.parameters(),lr=1e-4)

lat=[torch.load("../data/latents/"+f) for f in os.listdir("../data/latents/")]
lat=torch.cat(lat).to(device)

for step in range(2000):
    noise=torch.randn_like(lat)
    noisy=lat+noise*0.1
    pred=model(noisy)
    loss=((pred-noise)**2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step%100==0: print(step,loss.item())

torch.save(model.state_dict(),"../models/diffusion.pth")
print("Diffusion trained")
""")

# ---------------- generate_latents ----------------
write("generate_latents.py", """
import torch, os
from train_diffusion import Diff

device="cuda" if torch.cuda.is_available() else "cpu"
model=Diff().to(device)
model.load_state_dict(torch.load("../models/diffusion.pth"))
model.eval()

os.makedirs("../outputs/generated_latents/",exist_ok=True)

for i in range(50):
    z=torch.randn(1,128,32,32).to(device)
    for _ in range(50):
        z=z-model(z)*0.1
    torch.save(z,f"../outputs/generated_latents/{i}.pt")
print("Latents generated")
""")

# ---------------- decode_images ----------------
write("decode_images.py", """
import torch, os, cv2
from train_autoencoder import AE

device="cuda" if torch.cuda.is_available() else "cpu"
model=AE().to(device)
model.load_state_dict(torch.load("../models/autoencoder.pth"))
decoder=model.decoder

os.makedirs("../outputs/synthetic_images/",exist_ok=True)

for f in os.listdir("../outputs/generated_latents/"):
    z=torch.load("../outputs/generated_latents/"+f).to(device)
    img=decoder(z).detach().cpu().squeeze().numpy()*255
    cv2.imwrite(f"../outputs/synthetic_images/{f}.png",img)
print("Images decoded")
""")

print("\\n✅ ALL SCRIPTS CREATED INSIDE germinoma_ldm/scripts/")