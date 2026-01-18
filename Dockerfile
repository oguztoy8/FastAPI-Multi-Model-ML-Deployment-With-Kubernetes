# 1. Base Image: Slim versiyon kullanımı (Hafif ve güvenli)
FROM python:3.12.7-slim

# 2. Ortam Değişkenleri (Performans ve Loglama ayarları)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 3. Çalışma Dizini (Standart /app kullanımı)
WORKDIR /app

# 4. Sistem Bağımlılıkları ve Güvenlik (Healthcheck için curl ekliyoruz)
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# 5. Python Bağımlılıkları (Cache mekanizmasını kullanmak için önce sadece requirements kopyalanır)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# 6. Güvenlik: Root olmayan kullanıcı oluşturma
RUN groupadd -r appuser && useradd -r -g appuser appuser

# 7. Uygulama Kodunu Kopyalama
COPY . .

# 8. Dosya İzinleri (Appuser'ın dosyalara erişebilmesi için)
RUN chown -R appuser:appuser /app

# 9. Kullanıcı Değişimi (Root yetkisinden çıkılır)
USER appuser

# 10. Port Tanımı
EXPOSE 8000

# 11. Healthcheck (Konteynerin sağlıklı çalıştığını doğrular)
# Not: Uygulamanızda /health veya / anasayfa endpoint'i olduğundan emin olun.
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# 12. Başlatma Komutu
ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]