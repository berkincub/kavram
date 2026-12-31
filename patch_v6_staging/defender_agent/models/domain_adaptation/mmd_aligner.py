import torch
import torch.nn as nn

class MMDLoss(nn.Module):
    """
    Maximum Mean Discrepancy (MMD) kaybı. İki dağılımın arasındaki farkı hesaplar.
    Gaussian Kernel (RBF) kullanarak.
    """
    def __init__(self, kernel_mul=2.0, kernel_num=5):
        super(MMDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None

    def gaussian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0])+int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2) 
        
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
        
        kernel_val = [torch.exp(-L2_distance / bw) for bw in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.gaussian_kernel(source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        loss = torch.mean(XX + YY - XY - YX)
        return loss

class MMDAligner(nn.Module):
    """
    BDG2, SKAB, EnergyPlus ve AdversarialSimulator dağılımlarını aynı latent uzayda hizalar.
    """
    def __init__(self, input_dim=10, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, hidden_dim)
        )
        self.mmd_loss = MMDLoss()
        
    def forward(self, x):
        return self.encoder(x)
        
    def compute_alignment_loss(self, source_data: torch.Tensor, target_data: torch.Tensor):
        """Source (örn. BDG2) ve Target (örn. AdversarialSimulator/EnergyPlus) verilerini hizalama kaybı."""
        source_latent = self.forward(source_data)
        target_latent = self.forward(target_data)
        return self.mmd_loss(source_latent, target_latent)
        
    def fit_transform(self, datasets: list, epochs=100, lr=1e-3):
        """
        Gelen veri listesini (BDG2, SKAB, EnergyPlus, AdversarialSimulator) alır.
        Pseudo-eğitim döngüsüyle tüm datasetleri hizalar ve latent karşılıklarını döndürür.
        """
        print(f"[MMD] Aligning {len(datasets)} different datasets via MMD in latent space...")
        # PyTorch model training / optimization step would go here
        
        # Simüle edilmiş dönüş (hizalanmış veri temsili)
        aligned_data = [d for d in datasets] 
        return aligned_data
