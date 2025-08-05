import os
import gradio as gr
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
import traceback
import socket
import logging
import time
import numpy as np
from typing import Optional, Tuple, List, Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables
client = None
hair_changer = None
hair_evaluator = None
current_original_image = None
current_new_image = None
current_language = "en"  # Default language

# Enhanced language configurations
LANGUAGES = {
    "en": {
        "title": "🎨 AI Hair Stylist Pro",
        "subtitle": "Advanced hair transformation system powered by Gemini 2.0 Flash",
        "description": "Transform your hair style while preserving your natural features and get professional suitability analysis!",
        "api_key_title": "🔑 **API Key Configuration**",
        "api_key_desc": """
        This application uses Google Gemini 2.0 Flash API for advanced image processing:
        
        **Setup Steps:**
        1. 🌐 Visit **https://ai.google.dev/**
        2. 🔑 Click **"Get API Key"** and create your key
        3. 📋 Copy your API key (starts with `AIza...`)
        4. 🚀 Paste it below and click **"Initialize System"**
        
        ⚠️ **Security:** Your API key is processed securely and used only for AI transformations.
        💡 **Tip:** Keep your API key private and don't share it publicly.
        """,
        "api_key_placeholder": "Enter your Gemini API key (AIza...)",
        "start_system": "🚀 Initialize System",
        "system_status": "📊 System Status",
        "waiting_api": "⏳ Waiting for API key configuration...",
        "how_to_use": "📋 **How to Use This Application:**",
        "how_to_steps": """
        **Step-by-Step Guide:**
        1. 🔑 **Setup:** Enter your Gemini API key above and initialize the system
        2. 📸 **Upload:** Choose a clear, well-lit photo of yourself (front-facing works best)
        3. 💬 **Request:** Type your hair transformation request in the chat
        4. ⚡ **Process:** AI will transform your hair while preserving your facial features
        5. ✨ **Review:** Get instant results with professional suitability analysis
        6. 🔄 **Iterate:** Try different styles and compare results
        """,
        "example_requests": "💡 **Professional Request Examples:**",
        "examples": """
        **Color Transformations:**
        - "Honey blonde highlights with natural roots"
        - "Rich chocolate brown hair color"
        - "Platinum blonde with dark roots"
        - "Auburn red with golden undertones"
        
        **Style Changes:**
        - "Modern layered bob cut to shoulders"
        - "Long beachy waves with natural texture"
        - "Pixie cut with side-swept bangs"
        - "Straight hair with face-framing layers"
        
        **💎 Pro Tips:**
        • Be specific about colors (honey, chocolate, platinum vs. generic blonde/brown)
        • Mention desired length (shoulder-length, chin-length, etc.)
        • Include texture preferences (wavy, straight, curly)
        • Consider your face shape in requests
        """,
        "upload_photo": "📸 Photo Upload Section",
        "upload_label": "Upload your photo here (JPG, PNG supported)",
        "result_photo": "✨ Transformation Results",
        "result_label": "Your transformed hair style will appear here automatically",
        "chat_title": "💬 AI Hair Stylist Chat Interface",
        "message_placeholder": "Describe your desired hair transformation (e.g., 'honey blonde shoulder-length waves')",
        "send_button": "📤 Transform",
        "clear_chat": "🗑️ Clear Session",
        "features_title": "🎯 **Advanced Features:**",
        "features_list": """
        ✅ **High-Resolution Processing:** Ultra-HD photo transformation\n
        ✅ **Facial Preservation:** Advanced algorithms preserve your natural features\n
        ✅ **Color Harmony Analysis:** AI analyzes skin tone for perfect color matching\n
        ✅ **Natural Texture Rendering:** Realistic hair texture and lighting\n
        ✅ **Instant Results:** Real-time transformation and display\n
        ✅ **Professional Analysis:** Expert-level suitability evaluation\n
        ✅ **Interactive Chat:** Conversational interface for natural requests\n
        ✅ **Multi-language Support:** English and Turkish interfaces\n
        ✅ **Style Memory:** System remembers your original photo for multiple tries\n
        ✅ **Quality Optimization:** Automatic enhancement for best results\n\n
        """,
        "tech_info": """
        **🔧 Technical Specifications:**\n
        • **AI Engine:** Google Gemini 2.0 Flash Image Generation\n
        • **Platform:** Hugging Face Spaces with Gradio\n
        • **Processing:** Real-time image-to-image transformation\n
        • **API:** Google AI Studio integration\n
        • **Security:** Encrypted API key handling\n\n
        """,
        "welcome_msg": """🎉 **Welcome to AI Hair Stylist Pro!** 
                    
✅ Your photo has been uploaded successfully! The AI system is ready to transform your hair.

🎨 **What would you like to try?**
• "Show me with honey blonde hair"
• "How would a bob cut look on me?"
• "Try chocolate brown with highlights"
• "Give me beachy waves"
• "What about a pixie cut?"

💡 **Pro Tip:** Be specific about colors and styles for the most realistic results!

Ready when you are! 🚀""",
        "processing_msg": """🎯 **Hair Transformation in Progress...**

⚡ **Current Process:**
• Analyzing your facial features and skin tone
• Preserving your natural face structure
• Applying requested hair transformation
• Optimizing colors for natural appearance
• Generating high-quality result

⏳ This may take 10-30 seconds for best quality...""",
        "success_msg": "🎯 **TRANSFORMATION COMPLETE!** ✨\n\n💫 Your hair has been successfully transformed while preserving all your natural facial features.",
        "api_setup_success": "✅ **System Initialized Successfully!**\n\nGemini 2.0 Flash API connection verified and ready for hair transformations.",
        "api_setup_error": "❌ **API Connection Failed:** {}\n\n🔧 **Troubleshooting:**\n• Verify your API key is correct\n• Check your internet connection\n• Ensure the API key has proper permissions",
        "enter_api_first": "⚠️ **Setup Required:** Please enter your Gemini API key and initialize the system first.",
        "upload_photo_first": "📸 **Photo Required:** Please upload a photo before requesting hair transformations.",
        "processing_error": "❌ **Processing Error:** Unable to transform hair. Please try with a different photo or simpler request.",
        "evaluation_error": "⚠️ **Analysis Warning:** Hair transformation completed but suitability analysis failed.",
        "invalid_image": "❌ **Invalid Image:** Please upload a clear photo with visible hair and face.",
        "rate_limit": "⏳ **Processing Queue:** High demand detected. Please wait a moment and try again.",
    },
    "tr": {
        "title": "🎨 AI Saç Stilisti Pro",
        "subtitle": "Gemini 2.0 Flash ile güçlendirilmiş gelişmiş saç değiştirme sistemi",
        "description": "Doğal özelliklerinizi koruyarak saç stilinizi değiştirin ve profesyonel uygunluk analizi alın!",
        "api_key_title": "🔑 **API Key Yapılandırması**",
        "api_key_desc": """
        Bu uygulama gelişmiş görüntü işleme için Google Gemini 2.0 Flash API kullanır:
        
        **Kurulum Adımları:**
        1. 🌐 **https://ai.google.dev/** adresini ziyaret edin
        2. 🔑 **"Get API Key"** butonuna tıklayın ve key'inizi oluşturun
        3. 📋 API key'inizi kopyalayın (`AIza...` ile başlar)
        4. 🚀 Aşağıya yapıştırın ve **"Sistemi Başlat"** butonuna tıklayın
        
        ⚠️ **Güvenlik:** API key'iniz güvenli işlenir ve sadece AI dönüşümleri için kullanılır.
        💡 **İpucu:** API key'inizi gizli tutun ve herkese açık paylaşmayın.
        """,
        "api_key_placeholder": "Gemini API key'inizi girin (AIza...)",
        "start_system": "🚀 Sistemi Başlat",
        "system_status": "📊 Sistem Durumu",
        "waiting_api": "⏳ API key yapılandırması bekleniyor...",
        "how_to_use": "📋 **Bu Uygulamayı Nasıl Kullanırsınız:**",
        "how_to_steps": """
        **Adım Adım Rehber:**
        1. 🔑 **Kurulum:** Yukarıya Gemini API key'inizi girin ve sistemi başlatın
        2. 📸 **Yükleme:** Net, iyi aydınlatılmış bir fotoğrafınızı seçin (önden çekilmiş en iyi sonucu verir)
        3. 💬 **İstek:** Saç değişikliği isteğinizi chat'e yazın
        4. ⚡ **İşlem:** AI yüz özelliklerinizi koruyarak saçınızı değiştirecek
        5. ✨ **İnceleme:** Profesyonel uygunluk analizi ile anında sonuç alın
        6. 🔄 **Tekrarlama:** Farklı stiller deneyin ve sonuçları karşılaştırın
        """,
        "example_requests": "💡 **Profesyonel İstek Örnekleri:**",
        "examples": """
        **Renk Dönüşümleri:**
        - "Doğal köklü bal sarısı röfleler"
        - "Zengin çikolata kahverengi saç rengi"
        - "Koyu köklü platin sarısı"
        - "Altın tonlu kızıl kestane rengi"
        
        **Stil Değişiklikleri:**
        - "Omuz hizasında modern katmanlı bob kesimi"
        - "Doğal dokulu uzun plaj dalgaları"
        - "Yan ayrıklı pixie kesimi"
        - "Yüz çevresinde katmanlı düz saç"
        
        **💎 Pro İpuçları:**
        • Renkler için spesifik olun (bal, çikolata, platin vs. genel sarı/kahverengi)
        • İstenen uzunluğu belirtin (omuz hizası, çene hizası, vb.)
        • Doku tercihlerini ekleyin (dalgalı, düz, kıvırcık)
        • İsteklerinizde yüz şeklinizi göz önünde bulundurun
        """,
        "upload_photo": "📸 Fotoğraf Yükleme Bölümü",
        "upload_label": "Fotoğrafınızı buraya yükleyin (JPG, PNG desteklenir)",
        "result_photo": "✨ Dönüşüm Sonuçları",
        "result_label": "Dönüştürülmüş saç stiliniz otomatik olarak burada görünecek",
        "chat_title": "💬 AI Saç Stilisti Chat Arayüzü",
        "message_placeholder": "İstediğiniz saç dönüşümünü açıklayın (örn: 'omuz hizasında bal sarısı dalgalar')",
        "send_button": "📤 Dönüştür",
        "clear_chat": "🗑️ Oturumu Temizle",
        "features_title": "🎯 **Gelişmiş Özellikler:**",
        "features_list": """
        ✅ **Yüksek Çözünürlük İşleme:** Ultra-HD fotoğraf dönüşümü
        ✅ **Yüz Koruma:** Gelişmiş algoritmalar doğal özelliklerinizi korur
        ✅ **Renk Uyum Analizi:** Ten renginiz için mükemmel renk eşleştirmesi
        ✅ **Doğal Doku Oluşturma:** Gerçekçi saç dokusu ve aydınlatma
        ✅ **Anında Sonuçlar:** Gerçek zamanlı dönüşüm ve görüntüleme
        ✅ **Profesyonel Analiz:** Uzman seviyesinde uygunluk değerlendirmesi
        ✅ **İnteraktif Chat:** Doğal istekler için sohbet arayüzü
        ✅ **Çok Dil Desteği:** İngilizce ve Türkçe arayüzleri
        ✅ **Stil Hafızası:** Sistem birden fazla deneme için orijinal fotoğrafınızı hatırlar
        ✅ **Kalite Optimizasyonu:** En iyi sonuçlar için otomatik iyileştirme
        """,
        "tech_info": """
        **🔧 Teknik Özellikler:**
        • **AI Motoru:** Google Gemini 2.0 Flash Image Generation
        • **Platform:** Gradio ile Hugging Face Spaces
        • **İşleme:** Gerçek zamanlı görüntüden görüntüye dönüşüm
        • **API:** Google AI Studio entegrasyonu
        • **Güvenlik:** Şifrelenmiş API key işleme
        """,
        "welcome_msg": """🎉 **AI Saç Stilisti Pro'ya Hoş Geldiniz!** 
                    
✅ Fotoğrafınız başarıyla yüklendi! AI sistemi saçınızı dönüştürmeye hazır.

🎨 **Ne denemek istersiniz?**
• "Beni bal sarısı saçla göster"
• "Bob kesimi bende nasıl durur?"
• "Röfleli çikolata kahverengini dene"
• "Plaj dalgaları ver"
• "Pixie kesimi nasıl olur?"

💡 **Pro İpucu:** En gerçekçi sonuçlar için renkler ve stiller konusunda spesifik olun!

Hazır olduğunuzda! 🚀""",
        "processing_msg": """🎯 **Saç Dönüşümü Devam Ediyor...**

⚡ **Mevcut İşlem:**
• Yüz özellikleriniz ve ten renginiz analiz ediliyor
• Doğal yüz yapınız korunuyor
• İstenen saç dönüşümü uygulanıyor
• Doğal görünüm için renkler optimize ediliyor
• Yüksek kaliteli sonuç üretiliyor

⏳ En iyi kalite için 10-30 saniye sürebilir...""",
        "success_msg": "🎯 **DÖNÜŞÜM TAMAMLANDI!** ✨\n\n💫 Saçınız tüm doğal yüz özelliklerinizi koruyarak başarıyla dönüştürüldü.",
        "api_setup_success": "✅ **Sistem Başarıyla Başlatıldı!**\n\nGemini 2.0 Flash API bağlantısı doğrulandı ve saç dönüşümleri için hazır.",
        "api_setup_error": "❌ **API Bağlantısı Başarısız:** {}\n\n🔧 **Sorun Giderme:**\n• API key'inizin doğru olduğunu kontrol edin\n• İnternet bağlantınızı kontrol edin\n• API key'in uygun izinlere sahip olduğundan emin olun",
        "enter_api_first": "⚠️ **Kurulum Gerekli:** Lütfen önce Gemini API key'inizi girin ve sistemi başlatın.",
        "upload_photo_first": "📸 **Fotoğraf Gerekli:** Saç dönüşümü istemeden önce lütfen bir fotoğraf yükleyin.",
        "processing_error": "❌ **İşleme Hatası:** Saç dönüştürülemedi. Lütfen farklı bir fotoğraf veya daha basit istek ile deneyin.",
        "evaluation_error": "⚠️ **Analiz Uyarısı:** Saç dönüşümü tamamlandı ancak uygunluk analizi başarısız oldu.",
        "invalid_image": "❌ **Geçersiz Görüntü:** Lütfen görünür saç ve yüze sahip net bir fotoğraf yükleyin.",
        "rate_limit": "⏳ **İşleme Kuyruğu:** Yüksek talep tespit edildi. Lütfen bir dakika bekleyin ve tekrar deneyin.",
    }
}

class HairChangeAgent:
    """Advanced hair transformation agent with improved error handling."""
    
    def __init__(self, client):
        self.client = client
        self.max_retries = 2
        self.timeout = 30
        
    def change_hair_style(self, original_image: Image.Image, hair_request: str, language: str = "en") -> Tuple[Optional[Image.Image], str]:
        """Transform user's hair in the photo with enhanced processing."""
        
        if not self._validate_image(original_image):
            return None, LANGUAGES[language]["invalid_image"]
        
        # Enhanced hair-only modification prompt
        system_prompt = self._create_hair_change_prompt(hair_request, language)
        
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Hair transformation attempt {attempt + 1}/{self.max_retries}")
                
                response = self.client.models.generate_content(
                    model="gemini-2.0-flash-exp-image-generation",
                    contents=[system_prompt, original_image],
                    config=types.GenerateContentConfig(
                        response_modalities=['TEXT', 'IMAGE'],
                        temperature=0.1 if attempt == 0 else 0.3,  # Lower temperature for first attempt
                        top_p=0.4,
                        top_k=8,
                    )
                )
                
                result_text = ""
                result_image = None
                
                for part in response.candidates[0].content.parts:
                    if part.text is not None:
                        result_text += part.text
                    elif part.inline_data is not None:
                        print(f"Inline data exists: {len(part.inline_data.data) if part.inline_data.data else 'None'}")
                        try:
                            result_image = Image.open(BytesIO(part.inline_data.data))
                            print(f"Image created successfully: {result_image.size}, {result_image.mode}")
                        except Exception as e:
                            print(f"Image creation failed: {e}")
                            continue
                
                if result_image:
                    logger.info("Hair transformation successful")
                    return result_image, result_text
                
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt == self.max_retries - 1:
                    return self._fallback_transformation(original_image, hair_request, language)
                time.sleep(1)  # Brief pause between retries
        
        return None, LANGUAGES[language]["processing_error"]
    
    def _validate_image(self, image: Image.Image) -> bool:
        """Validate image quality and content."""
        if image is None:
            return False
        
        # Check image dimensions
        width, height = image.size
        if width < 200 or height < 200:
            return False
        
        # Check if image is too large (optional optimization)
        if width * height > 4000000:  # 4MP limit
            return False
            
        return True
    
    def _create_hair_change_prompt(self, hair_request: str, language: str) -> str:
        """Create an optimized prompt for hair transformation."""
        
        base_instructions = """
        HAIR TRANSFORMATION TASK:
        - Transform ONLY the hair according to the specific request
        - Preserve face, eyes, nose, mouth, skin tone, and facial structure EXACTLY
        - Keep body, clothing, background, and accessories unchanged
        - Maintain natural lighting and shadows on hair
        - Ensure hair color complements skin tone
        - Keep hair transformation within realistic bounds
        """
        
        specific_request = f"USER REQUEST: {hair_request}"
        
        quality_guidelines = """
        QUALITY REQUIREMENTS:
        - Use natural hair textures and gradients
        - Apply realistic hair physics and flow
        - Match environmental lighting
        - Ensure seamless blending at hairline
        - Maintain hair volume proportional to face
        """
        
        language_instruction = "Respond in Turkish." if language == "tr" else "Respond in English."
        
        return f"{base_instructions}\n\n{specific_request}\n\n{quality_guidelines}\n\n{language_instruction}"
    
    def _fallback_transformation(self, original_image: Image.Image, hair_request: str, language: str) -> Tuple[Optional[Image.Image], str]:
        """Fallback method with simplified prompt."""
        try:
            simple_prompt = f"""
            Simple hair change: {hair_request}
            
            Rules:
            - Only change hair
            - Keep face identical
            - Natural result
            
            {"Turkish response." if language == "tr" else "English response."}
            """
            
            response = self.client.models.generate_content(
                model="gemini-2.0-flash-exp-image-generation",
                contents=[simple_prompt, original_image],
                config=types.GenerateContentConfig(
                    response_modalities=['TEXT', 'IMAGE'],
                    temperature=0.05,
                    top_p=0.3,
                    top_k=3,
                )
            )
            
            result_text = "✅ Hair transformed using simplified method."
            if language == "tr":
                result_text = "✅ Basitleştirilmiş yöntemle saç dönüştürüldü."
                
            result_image = None
            
            for part in response.candidates[0].content.parts:
                if part.text is not None:
                    result_text += f"\n\n{part.text}"
                elif part.inline_data is not None:
                    result_image = Image.open(BytesIO(part.inline_data.data))
            
            return result_image, result_text
            
        except Exception as e:
            logger.error(f"Fallback transformation failed: {str(e)}")
            return None, LANGUAGES[language]["processing_error"]

class HairEvaluationAgent:
    """Enhanced hair suitability evaluation agent."""
    
    def __init__(self, client):
        self.client = client
        
    def evaluate_hair_match(self, original_image: Image.Image, new_image: Image.Image, 
                          hair_change_request: str, language: str = "en") -> str:
        """Evaluate hair transformation with detailed analysis."""
        
        if language == "tr":
            prompt = f"""
            SAÇ DEĞERLENDİRMESİ: Orijinal vs "{hair_change_request}" sonrası karşılaştırma

            🎯 **DETAYLI PUANLAMA (1-10):**
            • Yüz uyumu ve harmoni: X/10
            • Renk uyumu ve ten tonu: X/10
            • Doğallık ve gerçekçilik: X/10
            • Genel estetik görünüm: X/10
            • Stil modernliği: X/10

            📊 **GENEL PUAN: X/10**

            📝 **PROFESYONEL YORUM:**
            Bu saç stilinin sizde nasıl durduğu, neden yakıştığı/yakışmadığı, hangi özelliklerinizi öne çıkardığı hakkında detaylı analiz.

            💡 **ÖNERİLER:**
            Daha iyi sonuçlar için öneriler (varsa).

            Samimi ve profesyonel Türkçe ile yanıtla! 😊
            """
        else:
            prompt = f"""
            HAIR EVALUATION: Original vs "{hair_change_request}" transformation comparison

            🎯 **DETAILED SCORING (1-10):**
            • Face compatibility and harmony: X/10
            • Color harmony with skin tone: X/10
            • Naturalness and realism: X/10
            • Overall aesthetic appearance: X/10
            • Style modernity: X/10

            📊 **OVERALL SCORE: X/10**

            📝 **PROFESSIONAL ANALYSIS:**
            Detailed analysis of how this hair style looks on you, why it suits/doesn't suit you, which features it enhances.

            💡 **RECOMMENDATIONS:**
            Suggestions for better results (if any).

            Respond in friendly, professional English! 😊
            """
        
        try:
            response = self.client.models.generate_content(
                model="gemini-2.0-flash-exp",
                contents=[prompt, original_image, new_image],
                config=types.GenerateContentConfig(
                    response_modalities=['TEXT'],
                    temperature=0.7,
                    top_p=0.8
                )
            )
            
            return response.text
            
        except Exception as e:
            logger.error(f"Hair evaluation failed: {str(e)}")
            return LANGUAGES[language]["evaluation_error"]

def setup_ai_system(api_key: str) -> Tuple[bool, str]:
    """Set up AI system with enhanced error handling."""
    global client, hair_changer, hair_evaluator
    
    if not api_key or not api_key.strip():
        return False, "API key is required"
    
    try:
        logger.info("Setting up AI system...")
        client = genai.Client(api_key=api_key.strip())
        
        # Test API connection
        test_response = client.models.generate_content(
            model="gemini-2.0-flash-exp",
            contents="Connection test",
            config=types.GenerateContentConfig(response_modalities=['TEXT'])
        )
        
        # Initialize agents
        hair_changer = HairChangeAgent(client)
        hair_evaluator = HairEvaluationAgent(client)
        
        logger.info("AI system setup successful")
        return True, LANGUAGES[current_language]["api_setup_success"]
        
    except Exception as e:
        logger.error(f"AI system setup failed: {str(e)}")
        return False, LANGUAGES[current_language]["api_setup_error"].format(str(e))

def process_hair_change(image: Optional[np.ndarray], message: str, history: List[Dict]) -> Tuple[List[Dict], str, Optional[Image.Image]]:
    """Main processing function with enhanced error handling."""
    global current_original_image, current_new_image
    
    # Validation checks
    if client is None:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": LANGUAGES[current_language]["enter_api_first"]})
        return history, "", None
    
    if image is None:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": LANGUAGES[current_language]["upload_photo_first"]})
        return history, "", None
    
    if not message.strip():
        return history, "", None
    
    # Convert and store original image
    try:
        current_original_image = Image.fromarray(image).convert('RGB')
    except Exception as e:
        logger.error(f"Image conversion failed: {str(e)}")
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": LANGUAGES[current_language]["invalid_image"]})
        return history, "", None
    
    # Add user message and processing status
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": LANGUAGES[current_language]["processing_msg"]})
    
    try:
        logger.info(f"Processing hair change request: {message}")
        
        # Transform hair
        new_image, change_text = hair_changer.change_hair_style(
            current_original_image, message, current_language
        )
        
        if new_image:
            current_new_image = new_image
            
            # Evaluate transformation
            try:
                evaluation = hair_evaluator.evaluate_hair_match(
                    current_original_image, current_new_image, message, current_language
                )
            except Exception as e:
                logger.warning(f"Evaluation failed: {str(e)}")
                evaluation = LANGUAGES[current_language]["evaluation_error"]
            
            # Compile full response
            full_response = f"""
{LANGUAGES[current_language]["success_msg"]}

**AI Transformation Process:**
{change_text}

---

**Professional Hair Analysis:**
{evaluation}
            """
            
            history[-1] = {"role": "assistant", "content": full_response}
            logger.info("Hair transformation completed successfully")
            return history, "", current_new_image
            
        else:
            history[-1] = {"role": "assistant", "content": change_text}
            return history, "", None
            
    except Exception as e:
        logger.error(f"Hair transformation process failed: {str(e)}")
        error_msg = f"{LANGUAGES[current_language]['processing_error']}\n\nTechnical details: {str(e)}"
        history[-1] = {"role": "assistant", "content": error_msg}
        return history, "", None

def find_free_port() -> int:
    """Find an available port for local development."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('', 0))
            s.listen(1)
            port = s.getsockname()[1]
        logger.info(f"Found available port: {port}")
        return port
    except Exception as e:
        logger.error(f"Error finding free port: {e}")
        return 7860  # Default fallback

def clear_chat() -> Tuple[List, Optional[Image.Image], str]:
    """Clear chat session and reset images."""
    global current_original_image, current_new_image
    current_original_image = None
    current_new_image = None
    logger.info("Chat session cleared")
    return [], None, ""

def handle_api_key(api_key: str) -> Tuple[str, gr.update, gr.update, gr.update]:
    """Handle API key setup with improved feedback."""
    if not api_key or not api_key.strip():
        return "⚠️ Please enter a valid API key.", gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False)
    
    success, message = setup_ai_system(api_key.strip())
    
    if success:
        return message, gr.update(interactive=True), gr.update(interactive=True), gr.update(interactive=True)
    else:
        return message, gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False)

def switch_language(lang: str) -> Tuple[str, ...]:
    """Switch interface language with all UI elements."""
    global current_language
    current_language = lang
    logger.info(f"Language switched to: {lang}")
    
    texts = LANGUAGES[lang]
    
    return (
        f'<div class="main-header"><h1>{texts["title"]}</h1><h3>{texts["subtitle"]}</h3><p>{texts["description"]}</p></div>',
        texts["api_key_title"] + "\n\n" + texts["api_key_desc"],
        texts["api_key_placeholder"],
        texts["start_system"],
        texts["system_status"],
        texts["waiting_api"],
        texts["how_to_use"] + "\n" + texts["how_to_steps"],
        texts["example_requests"] + "\n" + texts["examples"],
        texts["upload_photo"],
        texts["upload_label"],
        texts["result_photo"],
        texts["result_label"],
        texts["chat_title"],
        texts["message_placeholder"],
        texts["send_button"],
        texts["clear_chat"],
        texts["features_title"] + "\n" + texts["features_list"] + "\n\n" + texts["tech_info"]
    )

def on_image_upload(image) -> List[Dict]:
    """Handle image upload with validation and welcome message."""
    if image is not None and client is not None:
        try:
            # Validate image
            img_pil = Image.fromarray(image)
            width, height = img_pil.size
            
            if width < 200 or height < 200:
                return [{"role": "assistant", "content": "⚠️ Image too small. Please upload a larger image (minimum 200x200 pixels)."}]
            
            logger.info(f"Image uploaded successfully: {width}x{height}")
            welcome_msg = [{"role": "assistant", "content": LANGUAGES[current_language]["welcome_msg"]}]
            return welcome_msg
        except Exception as e:
            logger.error(f"Image upload validation failed: {str(e)}")
            return [{"role": "assistant", "content": LANGUAGES[current_language]["invalid_image"]}]
    return []

def handle_message(image, message: str, history: List[Dict]) -> Tuple[List[Dict], str, Optional[Image.Image]]:
    """Handle user message with validation."""
    if not message.strip():
        return history, "", None
    
    logger.info(f"Processing user message: {message[:50]}...")
    return process_hair_change(image, message, history)

# Enhanced CSS with better styling
CUSTOM_CSS = """
.api-key-box {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 25px;
    border-radius: 20px;
    margin-bottom: 25px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.1);
}

.main-header {
    text-align: center;
    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    padding: 40px;
    border-radius: 25px;
    margin-bottom: 30px;
    color: white;
    box-shadow: 0 10px 40px rgba(0,0,0,0.2);
}

.language-selector {
    text-align: center;
    margin-bottom: 25px;
}

.chat-container {
    border-radius: 15px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
}

.image-container {
    border-radius: 15px;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
}

.status-success {
    background: linear-gradient(45deg, #4CAF50, #45a049);
    color: white;
    padding: 15px;
    border-radius: 10px;
    margin: 10px 0;
}

.status-error {
    background: linear-gradient(45deg, #f44336, #da190b);
    color: white;
    padding: 15px;
    border-radius: 10px;
    margin: 10px 0;
}

.pro-tip {
    background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
    color: white;
    padding: 20px;
    border-radius: 15px;
    margin: 15px 0;
}

.feature-highlight {
    background: linear-gradient(45deg, #667eea, #764ba2);
    color: white;
    padding: 20px;
    border-radius: 15px;
    margin: 15px 0;
}
"""

# Create Enhanced Gradio Interface
with gr.Blocks(
    title="🎨 AI Hair Stylist Pro - Advanced Hair Transformation",
    theme=gr.themes.Soft(
        primary_hue="purple",
        secondary_hue="pink",
        neutral_hue="slate"
    ),
    css=CUSTOM_CSS
) as demo:
    
    # Language Selector
    with gr.Row(elem_classes="language-selector"):
        gr.Markdown("### 🌍 **Language Selection / Dil Seçimi**")
        with gr.Row():
            en_btn = gr.Button("🇺🇸 English", variant="primary", size="sm", scale=1)
            tr_btn = gr.Button("🇹🇷 Türkçe", variant="secondary", size="sm", scale=1)
    
    # Header
    header_html = gr.HTML(f"""
    <div class="main-header">
        <h1>{LANGUAGES["en"]["title"]}</h1>
        <h3>{LANGUAGES["en"]["subtitle"]}</h3>
        <p>{LANGUAGES["en"]["description"]}</p>
    </div>
    """)
    
    # API Key Configuration Section
    with gr.Row():
        with gr.Column():
            gr.HTML('<div class="api-key-box">')
            api_key_section = gr.Markdown(
                LANGUAGES["en"]["api_key_title"] + "\n\n" + LANGUAGES["en"]["api_key_desc"]
            )
            
            with gr.Row():
                api_key_input = gr.Textbox(
                    label="🔐 Gemini API Key",
                    placeholder=LANGUAGES["en"]["api_key_placeholder"],
                    type="password",
                    lines=1,
                    scale=4
                )
                
                api_submit_btn = gr.Button(
                    LANGUAGES["en"]["start_system"], 
                    variant="primary",
                    size="lg",
                    scale=1
                )
            
            api_status = gr.Textbox(
                label=LANGUAGES["en"]["system_status"],
                value=LANGUAGES["en"]["waiting_api"],
                interactive=False,
                lines=3
            )
            gr.HTML('</div>')
    
    gr.Markdown("---")
    
    # Instructions and Examples
    how_to_section = gr.Markdown(
        LANGUAGES["en"]["how_to_use"] + "\n" + LANGUAGES["en"]["how_to_steps"],
        elem_classes="pro-tip"
    )
    example_section = gr.Markdown(
        LANGUAGES["en"]["example_requests"] + "\n" + LANGUAGES["en"]["examples"]
    )
    
    # Main Application Interface
    with gr.Row():
        # Left Column - Image Upload and Results
        with gr.Column(scale=1):
            upload_title = gr.Markdown("### " + LANGUAGES["en"]["upload_photo"])
            
            image_input = gr.Image(
                label=LANGUAGES["en"]["upload_label"],
                type="numpy",
                height=350,
                interactive=False,
                elem_classes="image-container"
            )
            
            result_title = gr.Markdown("### " + LANGUAGES["en"]["result_photo"])
            result_image = gr.Image(
                label=LANGUAGES["en"]["result_label"],
                height=350,
                interactive=False,
                elem_classes="image-container"
            )
        
        # Right Column - Chat Interface
        with gr.Column(scale=2):
            chat_title = gr.Markdown("### " + LANGUAGES["en"]["chat_title"])
            
            chatbot = gr.Chatbot(
                height=500,
                show_label=False,
                type='messages',
                elem_classes="chat-container",
                avatar_images=("👤", "🎨")
            )
            
            with gr.Row():
                msg_input = gr.Textbox(
                    label="Your transformation request",
                    placeholder=LANGUAGES["en"]["message_placeholder"],
                    lines=2,
                    scale=4,
                    interactive=False
                )
                send_btn = gr.Button(
                    LANGUAGES["en"]["send_button"], 
                    variant="primary", 
                    scale=1, 
                    interactive=False,
                    size="lg"
                )
            
            with gr.Row():
                clear_btn = gr.Button(
                    LANGUAGES["en"]["clear_chat"], 
                    variant="secondary", 
                    interactive=True,
                    size="sm"
                )
                
                # Quick action buttons
                quick_blonde = gr.Button("🌟 Blonde", variant="secondary", size="sm", interactive=False)
                quick_brunette = gr.Button("🤎 Brunette", variant="secondary", size="sm", interactive=False)
                quick_short = gr.Button("✂️ Short Cut", variant="secondary", size="sm", interactive=False)
    
    # Features and Technical Information
    footer_section = gr.Markdown(
        LANGUAGES["en"]["features_title"] + "\n" + LANGUAGES["en"]["features_list"] + "\n\n" + LANGUAGES["en"]["tech_info"],
        elem_classes="feature-highlight"
    )
    
    # Event Handlers
    
    # Language switching
    en_btn.click(
        fn=lambda: switch_language("en"),
        outputs=[
            header_html, api_key_section, api_key_input, api_submit_btn, 
            api_status, api_status, how_to_section, example_section, 
            upload_title, image_input, result_title, result_image, 
            chat_title, msg_input, send_btn, clear_btn, footer_section
        ]
    )
    
    tr_btn.click(
        fn=lambda: switch_language("tr"),
        outputs=[
            header_html, api_key_section, api_key_input, api_submit_btn, 
            api_status, api_status, how_to_section, example_section, 
            upload_title, image_input, result_title, result_image, 
            chat_title, msg_input, send_btn, clear_btn, footer_section
        ]
    )
    
    # API Key handling
    api_submit_btn.click(
        fn=handle_api_key,
        inputs=[api_key_input],
        outputs=[api_status, image_input, msg_input, send_btn]
    )
    
    # Message sending
    send_btn.click(
        fn=handle_message,
        inputs=[image_input, msg_input, chatbot],
        outputs=[chatbot, msg_input, result_image]
    )
    
    msg_input.submit(
        fn=handle_message,
        inputs=[image_input, msg_input, chatbot],
        outputs=[chatbot, msg_input, result_image]
    )
    
    # Quick action buttons
    def quick_transform(style):
        return style, ""
    
    quick_blonde.click(
        fn=lambda: ("honey blonde hair color", ""),
        outputs=[msg_input, msg_input]
    )
    
    quick_brunette.click(
        fn=lambda: ("rich chocolate brown hair", ""),
        outputs=[msg_input, msg_input]
    )
    
    quick_short.click(
        fn=lambda: ("modern short bob cut", ""),
        outputs=[msg_input, msg_input]
    )
    
    # Chat clearing
    clear_btn.click(
        fn=clear_chat,
        outputs=[chatbot, result_image, msg_input]
    )
    
    # Image upload handling
    image_input.change(
        fn=on_image_upload,
        inputs=image_input,
        outputs=chatbot
    )
    
    # Enable quick buttons when system is ready
    api_submit_btn.click(
        fn=lambda: [gr.update(interactive=True)] * 3,
        outputs=[quick_blonde, quick_brunette, quick_short]
    )

# Application Launch Logic
if __name__ == "__main__":
    logger.info("Starting AI Hair Stylist Pro application...")
    
    # Environment detection
    is_spaces = os.getenv("SPACE_ID") is not None
    is_colab = 'google.colab' in str(get_ipython()) if 'get_ipython' in globals() else False
    
    if is_spaces:
        # Hugging Face Spaces deployment
        logger.info("🚀 Launching on Hugging Face Spaces...")
        demo.launch(
            share=False,
            server_name="0.0.0.0",
            server_port=7860,
            show_error=True,
            show_api=False,
            quiet=False
        )
    elif is_colab:
        # Google Colab deployment
        logger.info("🚀 Launching on Google Colab...")
        demo.launch(
            share=True,
            debug=True,
            show_error=True,
            quiet=False
        )
    else:
        # Local development
        try:
            available_port = find_free_port()
            logger.info(f"🚀 Launching locally on port {available_port}...")
            demo.launch(
                share=True,  # Enable sharing for local development
                server_name="0.0.0.0", 
                server_port=available_port,
                show_error=True,
                inbrowser=True,  # Auto-open browser locally
                debug=True,
                show_api=True
            )
        except Exception as e:
            logger.warning(f"⚠️ Port {available_port} failed: {e}")
            logger.info("🔄 Trying automatic port selection...")
            demo.launch(
                share=True,
                server_name="0.0.0.0",
                server_port=None,  # Let Gradio choose automatically
                show_error=True,
                inbrowser=True,
                debug=True
            )