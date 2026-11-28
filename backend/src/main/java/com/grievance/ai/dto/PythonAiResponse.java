package com.grievance.ai.dto;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import lombok.*;
import java.util.Map;

@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@JsonIgnoreProperties(ignoreUnknown = true)
public class PythonAiResponse {
    private String complaint_text;
    private String location;
    private String language;
    private CategoryResult category;
    private UrgencyResult urgency;
    private PriorityResult priority;
    private String model_version;

    @Getter @Setter @NoArgsConstructor @AllArgsConstructor
    @JsonIgnoreProperties(ignoreUnknown = true)
    public static class CategoryResult {
        private String predicted_category;
        private Double confidence;
        private String model_name;
    }

    @Getter @Setter @NoArgsConstructor @AllArgsConstructor
    @JsonIgnoreProperties(ignoreUnknown = true)
    public static class UrgencyResult {
        private String predicted_urgency;
        private Double confidence;
        private Map<String, Double> entailment_scores;
        private String selected_hypothesis;
        private Boolean needs_human_review;
        private String rationale;
    }

    @Getter @Setter @NoArgsConstructor @AllArgsConstructor
    @JsonIgnoreProperties(ignoreUnknown = true)
    public static class PriorityResult {
        private String priority_level;
        private Double priority_score;
        private String handling_guidance;
        private Integer target_sla_hours;
        private Boolean needs_human_review;
    }
}

