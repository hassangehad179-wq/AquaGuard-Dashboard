from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import numpy as np

app = FastAPI(title="AquaGuard API", version="0.2.0")

# 1. تحديث قالب الحساس الواحد عشان يشمل (الأكسجين، الحرارة، الـ pH)
class SensorNode(BaseModel):
    x: int
    y: int
    do_value: float       # قراءة الأكسجين الذائب (mg/L)
    temp_value: float     # قراءة درجة الحرارة (C)
    ph_value: float       # قراءة الأس الهيدروجيني (pH)

# 2. قالب المدخلات الكاملة للـ Simulation
class SimulationInput(BaseModel):
    grid_size: int = 30
    power: int = 2
    sensors: List[SensorNode]

# دالة حساب الـ IDW الرياضية (مخصصة للأكسجين الذائب لأنه متغير مكانياً)
def calculate_idw(x_grid, y_grid, sensors, power):
    mesh = np.zeros(x_grid.shape)
    for i in range(x_grid.shape[0]):
        for j in range(x_grid.shape[1]):
            px, py = x_grid[i, j], y_grid[i, j]
            weights = []
            values = []
            exact_match = False
            
            for s in sensors:
                dist = np.sqrt((px - s.x)**2 + (py - s.y)**2)
                if dist == 0:
                    mesh[i, j] = s.do_value
                    exact_match = True
                    break
                w = 1.0 / (dist ** power)
                weights.append(w)
                values.append(s.do_value)
                
            if not exact_match:
                mesh[i, j] = np.sum(np.array(values) * np.array(weights)) / np.sum(weights)
    return mesh

# 3. الـ Endpoint الرئيسي بعد التحديث
@app.post("/simulate", summary="Run Full Water Quality Simulation")
def run_simulation(data: SimulationInput):
    
    # حسابات الـ IDW للأكسجين الذائب (DO)
    x_grid, y_grid = np.meshgrid(np.arange(data.grid_size), np.arange(data.grid_size))
    heatmap_mesh = calculate_idw(x_grid, y_grid, data.sensors, data.power)
    
    # إيجاد أقل قيمة أكسجين في الحوض لتحديد الخطر
    min_do = float(np.min(heatmap_mesh))
    
    # حساب متوسط درجة الحرارة ومتوسط الـ pH في الحوض (لأن انتشارهم متجانس)
    avg_temp = float(np.mean([s.temp_value for s in data.sensors]))
    avg_ph = float(np.mean([s.ph_value for s in data.sensors]))
    
    # --- نظام اتخاذ القرار الذكي المتعدد (Multi-Criteria Decision Making) ---
    actions = []
    status = "NORMAL"
    
    # أ) فحص الأكسجين الذائب
    if min_do < 4.0:
        status = "CRITICAL"
        actions.append("TRIGGER_AERATORS_HIGH_SPEED")
    elif min_do < 5.5:
        if status != "CRITICAL": status = "WARNING"
        actions.append("TRIGGER_AERATORS_LOW_SPEED")
        
    # ب) فحص درجة الحرارة (مثال: لو أعلى من 30 درجة مئوية خطر على البلطي)
    if avg_temp > 30.0:
        status = "CRITICAL"
        actions.append("START_WATER_COOLING_PUMPS")
        
    # ج) فحص الـ pH (المثالي للسمك بين 6.5 و 8.5)
    if avg_ph < 6.5:
        status = "CRITICAL"
        actions.append("ALERT_LOW_PH_ADD_ALKALINE_BUFFER")
    elif avg_ph > 8.5:
        status = "CRITICAL"
        actions.append("ALERT_HIGH_PH_ADD_ACID_BUFFER")
        
    # لو كل المعاملات سليمة
    if not actions:
        actions.append("KEEP_SYSTEM_MONITORING")

    # المخرجات الشاملة للـ API
    return {
        "system_status": status,
        "analytics": {
            "minimum_do_mg_L": round(min_do, 2),
            "average_temperature_C": round(avg_temp, 2),
            "average_ph": round(avg_ph, 2)
        },
        "actuator_commands": actions,
        "heatmap_mesh": heatmap_mesh.tolist()
    }