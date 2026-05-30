import streamlit as st
import pandas as pd
import joblib

# Sayfa Ayarları
st.set_page_config(page_title="Pokemon Yapay Zeka", page_icon="🐉")

# 1. Kaydettiğimiz Modelleri Yükleme
model = joblib.load('svm_model.pkl')
scaler = joblib.load('scaler.pkl')
pca = joblib.load('pca.pkl')
model_columns = joblib.load('model_columns.pkl')

# 2. Arayüz Başlıkları
st.title("Pokemon Efsanevi mi? Tahmin Uygulaması 🎮")
st.write("Aşağıya bir Pokemon'un özelliklerini girin, Yapay Zeka (SVM) tahmin etsin!")

# 3. Kullanıcıdan Veri Alma (Eksik olan özellikleri ekledik ve 2 sütuna böldük)
col1, col2 = st.columns(2)

with col1:
    hp = st.slider("HP (Can)", min_value=10, max_value=250, value=100)
    attack = st.slider("Saldırı Gücü (Attack)", min_value=10, max_value=200, value=100)
    defense = st.slider("Savunma (Defense)", min_value=10, max_value=200, value=100)

with col2:
    sp_attack = st.slider("Özel Saldırı (Sp. Atk)", min_value=10, max_value=200, value=100)
    sp_defense = st.slider("Özel Savunma (Sp. Def)", min_value=10, max_value=200, value=100)
    speed = st.slider("Hız (Speed)", min_value=10, max_value=200, value=100)

# Pokemon Türleri
turler = ['grass', 'fire', 'water', 'bug', 'normal', 'poison', 'electric', 'ground', 'fairy', 'fighting', 'psychic', 'rock', 'ghost', 'ice', 'dragon', 'dark', 'steel', 'flying']
type1 = st.selectbox("Pokemon'un Birinci Türü (Type 1)", turler)

# 4. Tahmin Butonu ve İşlemler
if st.button("🔮 Tahmin Et!"):
    # HARİKA DÜZELTME: Kafadan 50 vermek yerine, eğitim verisinin "gerçek ortalamalarını" kullanıyoruz!
    input_data = {col: mean_val for col, mean_val in zip(model_columns, scaler.mean_)}
    
    # Kullanıcının ekrandan girdiği güçleri yerleştiriyoruz
    input_data['hp'] = hp
    input_data['attack'] = attack
    input_data['defense'] = defense
    input_data['sp_attack'] = sp_attack
    input_data['sp_defense'] = sp_defense
    input_data['speed'] = speed
    input_data['base_total'] = hp + attack + defense + sp_attack + sp_defense + speed
    
    # Tür ayarlarını yaparken, önce eski ortalama tür değerlerini 0'lıyoruz
    for col in input_data:
        if col.startswith('type1_') or col.startswith('type2_'):
            input_data[col] = 0
            
    # Kullanıcının seçtiği türü 1 yapıyoruz
    type_col = f'type1_{type1}'
    if type_col in input_data:
        input_data[type_col] = 1
        
    df_input = pd.DataFrame([input_data])
    
    # Veriyi modele uygun hale getirme
    scaled_input = scaler.transform(df_input)
    pca_input = pca.transform(scaled_input)
    
    # Modelin Tahmini
    prediction = model.predict(pca_input)
    
    st.divider()
    # Sonucu Ekrana Yazdırma
    if prediction[0] == 1:
        st.success("🎉 TAHMİN: Bu Pokemon EFSANEVİ! (Legendary)")
        st.balloons()
    else:
        st.info("Bu Pokemon çok sevimli ama EFSANEVİ DEĞİL (Normal).")