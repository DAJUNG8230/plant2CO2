"""Auditable area-times-scenario arithmetic; no inference or carbon measurement."""
import math

SCENARIOS = {
    'grass_cover': {'label': '草生栽培', 'coefficient': 0.400, 'range_t_co2e_ha_year': [1.0, 7.0]},
    'cropland': {'label': '耕作田區', 'coefficient': 0.350, 'range_t_co2e_ha_year': [3.0, 4.0]},
    'orchard_cover': {'label': '果園草生', 'coefficient': 0.235, 'range_t_co2e_ha_year': [1.1, 3.6]},
}


def calculate_scenario(vegetation_pixels, gsd_cm_per_pixel, coefficient):
    values = (vegetation_pixels, gsd_cm_per_pixel, coefficient)
    if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in values):
        raise ValueError('像素數、GSD 與係數必須是有限數值。')
    pixels, gsd, rate = map(float, values)
    if pixels < 0 or not pixels.is_integer() or gsd <= 0 or rate < 0:
        raise ValueError('像素數須為非負整數，GSD 須大於零，係數須為非負數。')
    pixel_area = (gsd / 100.0) * (gsd / 100.0)
    area = pixels * pixel_area
    annual = area * rate
    if not all(math.isfinite(value) for value in (pixel_area, area, annual)):
        raise ValueError('GSD、面積或情境估值超出可計算範圍。')
    return {'pixel_area_m2': pixel_area, 'vegetation_area_m2': area,
            'annual_scenario_estimate_kg_co2e': annual,
            'coefficient_application': 'hypothetical_land_management_scenario',
            'is_measured_carbon_sink': False,
            'limitation': '假設情境係數乘植被投影面積；非實測碳匯量、非認證碳權。'}
