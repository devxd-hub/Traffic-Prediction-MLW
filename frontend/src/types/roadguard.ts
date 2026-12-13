/**
 * Shared TypeScript Contracts Aligned 1:1 with ROADGUARD Backend OpenAPI/Pydantic Schemas (C31).
 */

export interface ResponseMeta {
  api_version: string;
  timestamp_utc: string;
  request_id?: string | null;
}

export interface APIResponse<T> {
  success: boolean;
  status: string;
  data: T | null;
  message?: string | null;
  meta: ResponseMeta;
}

export interface ErrorDetail {
  code: string;
  message: string;
  status_code: number;
  details: Array<Record<string, unknown>>;
}

export interface ErrorResponse {
  success: false;
  status: string;
  error: ErrorDetail;
  meta: ResponseMeta;
}

// --- System & Health (C1–C4) ---

export interface ComponentStatus {
  name: string;
  status: string;
  detail: string;
  details?: Record<string, unknown>;
}

export interface HealthCheckData {
  service?: string;
  version?: string;
  environment?: string;
  overall_status: string;
  app_env?: string;
  api_v1_prefix?: string;
  startup_validated: boolean;
  components: ComponentStatus[];
  blocked_upstream_capabilities?: string[];
}

export interface SystemInfoData {
  api_v1_prefix: string;
  docs_url: string;
  openapi_url: string;
  available_endpoints: string[];
  settings: Record<string, unknown>;
}

// --- Authentication & Users (C26–C27) ---

export type UserRole = 'user' | 'admin';

export interface UserPublic {
  user_id: string;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  created_at_utc: string;
}

export interface UserRegisterRequest {
  email: string;
  full_name: string;
  password: string;
}

export interface UserLoginRequest {
  email: string;
  password: string;
}

export interface TokenData {
  access_token: string;
  token_type: 'bearer';
  expires_in_seconds: number;
  expires_at_utc: string;
  user: UserPublic;
}

export interface LogoutData {
  revoked: boolean;
  user_id: string;
}

// --- Traffic Forecast & History (C16–C17 / C32) ---

export interface TrafficObservationStep {
  timestamp: string;
  traffic_speed: number | null;
}

export interface TrafficForecastRequest {
  dataset_id?: 'metr_la' | 'pems_bay';
  model?: string;
  horizon_minutes?: 15 | 30 | 60;
  sensor_id?: string | null;
  test_index?: number;
  historical_observations?: TrafficObservationStep[] | null;
  persist?: boolean;
}

export interface TrafficForecastData {
  prediction_id: string;
  dataset_id: string;
  sensor_id: string;
  road_id: string | null;
  model_name: string;
  model_version: string;
  forecast_horizon_minutes: number;
  predicted_value: number;
  target_unit: string;
  prediction_timestamp: string;
  forecast_timestamp?: string | null;
  input_timestamp?: string | null;
  data_source?: string;
  prediction_status: string;
  persisted: boolean;
  warnings: string[];
}

export interface TrafficHistoryRecord {
  observation_id: number;
  dataset_id: string;
  sensor_id: string;
  road_id: string | null;
  observed_at_utc: string;
  traffic_speed_mph: number | null;
  measurement_unit: string;
  source_name: string;
  is_outage_zero: boolean;
  latitude: number | null;
  longitude: number | null;
  srid: number;
  metadata: Record<string, unknown>;
}

export interface TrafficHistoryData {
  count: number;
  filters: Record<string, unknown>;
  records: TrafficHistoryRecord[];
  coverage_notes: string[];
}

export interface TrafficSensorSummary {
  dataset_id: string;
  sensor_id: string;
  sensor_index: number;
  observation_count: number;
  zero_reading_pct: number;
  min_speed_mph: number | null;
  max_speed_mph: number | null;
  mean_speed_nonzero_mph: number | null;
  road_id: string | null;
  latitude: number | null;
  longitude: number | null;
  metadata_status: string;
}

export interface TrafficSensorsListData {
  count: number;
  dataset_filter: string | null;
  geocoded_count: number;
  sensors: TrafficSensorSummary[];
}

export interface TrafficWindowData {
  dataset_id: 'metr_la' | 'pems_bay' | string;
  sensor_id: string;
  road_id: string | null;
  test_index: number;
  data_source: string;
  measurement_unit: string;
  steps: TrafficObservationStep[];
}

// --- Risk, Hotspots, Explanations & Anomalies (C18–C21 / C33–C36) ---

export type RiskModelId = 'logistic_regression' | 'random_forest' | 'xgboost';

export interface AccidentRiskFeatureInput {
  model_id?: RiskModelId;
  Weather: string;
  Road_Type: string;
  Time_of_Day: string;
  Traffic_Density: number;
  Speed_Limit: number;
  Number_of_Vehicles: number;
  Driver_Alcohol: number;
  Road_Condition: string;
  Vehicle_Type: string;
  Driver_Age: number;
  Driver_Experience: number;
  Road_Light_Condition: string;
  allow_missing_feature_values?: boolean;
  persist?: boolean;
}

export interface RiskPredictionData {
  prediction_id: string;
  target_definition?: string;
  road_or_geographical_identifier?: string | null;
  prediction_timestamp?: string;
  prediction_horizon?: string;
  relative_risk_score: number;
  predicted_class: number;
  risk_category: string;
  decision_threshold: number;
  model_name: string;
  model_version: string;
  calibration_status: string;
  is_hypothetical: boolean;
  persisted: boolean;
  warnings: string[];
}

export interface RiskHotspotsQueryParams {
  min_lat?: number;
  min_lon?: number;
  max_lat?: number;
  max_lon?: number;
  latitude?: number;
  longitude?: number;
  radius_m?: number;
  highway_class?: string;
  include_city_aggregates?: boolean;
  limit?: number;
}

export interface HistoricalAccidentSummary {
  records_count: number;
  total_accidents_reported: number;
  total_fatalities_reported: number;
  source_datasets: string[];
}

export interface GeoRoadRiskHotspot {
  road_id: string;
  road_name: string | null;
  highway_class: string | null;
  region_name: string;
  srid: number;
  centroid_lat: number;
  centroid_lon: number;
  distance_m: number | null;
  predicted_risk: Record<string, unknown> | null;
  historical_accident_summary: HistoricalAccidentSummary | null;
  is_predicted_risk_only: boolean;
  is_confirmed_accident_location: boolean;
}

export interface RiskHotspotsData {
  srid: number;
  query_mode: 'bbox' | 'radius';
  total_road_hotspots: number;
  hotspots: GeoRoadRiskHotspot[];
  nearby_recorded_accidents: Array<Record<string, unknown>>;
  unmapped_city_aggregates: Array<Record<string, unknown>>;
  coverage_notes: string[];
}

export interface FeatureContribution {
  feature_name: string;
  rank: number;
  contribution_value: number;
  contribution_direction: string;
  feature_value?: unknown;
}

export interface ExplanationSummary {
  explanation_id: string;
  explanation_scope: string;
  prediction_id: string | null;
  task_domain: string;
  model_name: string;
  model_version: string;
  target_variable: string;
  prediction_output_reference?: Record<string, unknown> | null;
  top_drivers: FeatureContribution[];
  warnings_and_limitations: string[];
}

export interface RiskExplanationData {
  prediction: RiskPredictionData;
  explanation: ExplanationSummary;
  is_causal: false;
  persisted: boolean;
}

export interface AnomalyDetectRequest {
  dataset_id?: 'metr_la' | 'pems_bay';
  sensor_id?: string | null;
  test_index?: number;
  observations?: TrafficObservationStep[] | null;
  feature_vector?: number[] | null;
  include_explanation?: boolean;
  persist?: boolean;
}

export type DetectionStatus =
  | 'NORMAL'
  | 'STATISTICAL_ANOMALY'
  | 'POSSIBLE_TRAFFIC_DISRUPTION'
  | 'SENSOR_OUTAGE_EXCLUDED';

export interface AnomalyEvent {
  event_id: string;
  schema_version?: string;
  dataset_id: string;
  sensor_id: string;
  road_segment_id?: string | null;
  road_id?: string | null;
  timestamp?: string;
  event_timestamp_utc?: string;
  anomaly_score: number | null;
  detection_threshold: number;
  detection_status: DetectionStatus | string;
  event_category: string | null;
  observed_speed_mph?: number | null;
  traffic_observation?: {
    traffic_speed_mph?: number | null;
    expected_baseline_speed_mph?: number | null;
    clean_speed_change_mph?: number | null;
  };
  model_name?: string | null;
  model_version?: string | null;
  is_confirmed_incident?: boolean;
  warnings?: string[];
}

export interface AnomalyDetectData {
  event: AnomalyEvent;
  explanation: ExplanationSummary | null;
  is_confirmed_incident: false;
  persisted: boolean;
  error?: string | null;
}

export interface AnomalyEventsListData {
  count: number;
  events: AnomalyEvent[];
}

export interface RiskDatasetSample {
  record_id: string;
  original_row_index: number;
  split: string;
  features: Omit<AccidentRiskFeatureInput, 'model_id' | 'allow_missing_feature_values' | 'persist'>;
}

export interface RiskSamplesData {
  source_dataset: string;
  samples: RiskDatasetSample[];
  latest_prediction: Record<string, unknown> | null;
}

// --- Knowledge Search & AI Chat (C22–C23 / C37) ---

export interface CitationItem {
  citation_number: number;
  doc_id?: string;
  chunk_id?: string;
  chunk_key?: string;
  title: string;
  source: string;
  category?: string;
  page?: number | null;
  section?: string | null;
  document_identifier?: string;
  quoted_excerpt?: string;
  formatted_reference: string;
}

export type KnowledgeCategory =
  | 'laws_and_regulations'
  | 'government_reports'
  | 'road_safety_guidelines'
  | 'research_papers'
  | 'technical_documentation'
  | 'mv_act'
  | 'nhai'
  | 'who'
  | 'research'
  | 'ml_docs';

export interface KnowledgeSearchRequest {
  query: string;
  top_k?: number;
  category?: KnowledgeCategory | null;
}

export interface KnowledgeChunkHit {
  chunk_id: string;
  title: string;
  source: string;
  category: string;
  page: number | null;
  section: string | null;
  excerpt: string;
  score: number | null;
}

export interface KnowledgeSearchData {
  query: string;
  category_filter: string | null;
  total_hits: number;
  context_text: string;
  hits: KnowledgeChunkHit[];
  citations: CitationItem[];
}

export interface AIChatRequest {
  message: string;
  session_id?: string | null;
  traffic_input?: Record<string, unknown> | null;
  risk_input?: Record<string, unknown> | null;
  anomaly_input?: Record<string, unknown> | null;
  scenario_input?: Record<string, unknown> | null;
  identifiers?: string[] | null;
  location_name?: string | null;
  test_index?: number;
  expect_json?: boolean;
  generate_report?: boolean;
}

export interface AIChatData {
  orchestration_status: string;
  session_id: string;
  query: string;
  intent: string;
  intent_confidence: number;
  is_follow_up: boolean;
  tools_selected: string[];
  tool_outputs: Array<Record<string, unknown>>;
  anomaly_output?: Record<string, unknown> | null;
  scenario_result?: Record<string, unknown> | null;
  generated_report?: GeneratedReport | null;
  report_validation?: ReportValidationResult | null;
  answer_text: string;
  citations: CitationItem[];
  response_validation?: Record<string, unknown> | null;
  citation_validation?: Record<string, unknown> | null;
  session_turns_count: number;
  discussed_sensors: string[];
  discussed_cities: string[];
  model_name: string;
  provider: string;
  error?: string | null;
}

// --- Scenarios & Reports (C24–C25 / C38–C39) ---

export type ScenarioType =
  | 'increased_rainfall'
  | 'increased_traffic_volume'
  | 'reduced_road_speed'
  | 'temporary_road_disruption';

export interface ScenarioSimulateRequest {
  scenario_type: ScenarioType;
  domain: 'accident_risk' | 'traffic_forecasting';
  model_id?: string | null;
  parameters?: Record<string, unknown>;
  label?: string | null;
  baseline_input: Record<string, unknown>;
  include_explanation?: boolean;
  include_knowledge?: boolean;
  knowledge_top_k?: number;
}

export interface FeatureChangeRecord {
  feature_name: string;
  original_value: unknown;
  modified_value: unknown;
  rationale?: string;
}

export interface ScenarioSimulateData {
  is_hypothetical: true;
  scenario_config: Record<string, unknown>;
  domain: string;
  model_name: string;
  model_version: string;
  baseline_observation: Record<string, unknown>;
  modified_hypothetical_input: Record<string, unknown>;
  feature_changes: FeatureChangeRecord[];
  baseline_prediction: Record<string, unknown>;
  scenario_prediction: Record<string, unknown>;
  absolute_difference: number;
  percentage_difference: number | null;
  metric_name: string;
  metric_unit: string;
  baseline_explanation: ExplanationSummary | null;
  scenario_explanation: ExplanationSummary | null;
  supporting_knowledge_context: string;
  citations: CitationItem[];
  uncertainty_and_limitations: string[];
  generated_at_utc?: string;
}

export type ReportType =
  | 'traffic_forecasting'
  | 'accident_risk'
  | 'anomaly_detection'
  | 'scenario_comparison'
  | 'general_road_safety';

export interface ReportGenerateRequest {
  report_type: ReportType;
  prediction?: Record<string, unknown> | null;
  anomaly_event?: Record<string, unknown> | null;
  explanation?: Record<string, unknown> | null;
  sensor_metadata?: Record<string, unknown> | null;
  historical_city_context?: Record<string, unknown> | null;
  forecast_request?: TrafficForecastRequest | null;
  risk_request?: AccidentRiskFeatureInput | null;
  anomaly_request?: AnomalyDetectRequest | null;
  scenario_request?: ScenarioSimulateRequest | null;
  knowledge_query?: string | null;
  synthesized_answer?: string | null;
  supporting_knowledge?: string | null;
  citations?: CitationItem[];
  include_markdown?: boolean;
  strict_validation?: boolean;
  persist?: boolean;
}

export interface GeneratedReport {
  report_id: string;
  report_type: ReportType | string;
  title: string;
  generated_at_utc: string;
  model_name: string | null;
  model_version: string | null;
  prediction_identifier: string | null;
  sections: {
    overview?: string | null;
    road_or_segment_details?: unknown;
    prediction_results?: unknown;
    risk_indicators?: unknown;
    model_explanation?: unknown;
    supporting_knowledge?: string | null;
    limitations?: string[] | null;
  };
  citations: CitationItem[];
  source_metadata: Record<string, unknown>;
}

export interface ReportValidationIssue {
  severity: string;
  code: string;
  message: string;
}

export interface ReportValidationResult {
  valid: boolean;
  issues: ReportValidationIssue[];
  checked_fields?: string[];
}

export interface ReportGenerateData {
  report: GeneratedReport;
  markdown: string | null;
  validation: ReportValidationResult;
  archive_id?: string | null;
  persisted?: boolean;
}

export interface StoredReportSummary {
  archive_id: string;
  report_type: ReportType | string;
  report: GeneratedReport;
  validation: ReportValidationResult;
  markdown: string | null;
  created_at_utc: string;
}

export interface ReportArchiveListData {
  count: number;
  reports: StoredReportSummary[];
}
