import mongoose from 'mongoose';

const yieldSchema = new mongoose.Schema({
  district:    { type: String, required: true, index: true },
  season:      { type: String, required: true, index: true },
  kind:        { type: String, enum: ['observed', 'forecast'], required: true },
  yield_t_ha:  { type: Number, required: true },
  area_ha:     Number,
  // forecast-only fields
  trend:       Number,
  lo80: Number, hi80: Number,
  lo90: Number, hi90: Number,
  anomaly_pct: Number,
});

yieldSchema.index({ district: 1, season: 1 }, { unique: true });

export const Yield = mongoose.model('Yield', yieldSchema);
