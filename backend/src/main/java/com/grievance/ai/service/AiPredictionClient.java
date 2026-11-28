package com.grievance.ai.service;

import com.grievance.ai.dto.PythonAiResponse;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;

import java.util.HashMap;
import java.util.Map;

@Service
@Slf4j
public class AiPredictionClient {

    private final WebClient webClient;

    public AiPredictionClient(@Value("${ml.service.url:http://localhost:8000}") String mlServiceUrl) {
        this.webClient = WebClient.builder()
                .baseUrl(mlServiceUrl)
                .build();
    }

    public PythonAiResponse getAiPredictions(String complaintText, String location, String language) {
        log.info("Invoking Python FastAPI ML microservice for grievance text (len={})...", complaintText.length());

        Map<String, Object> body = new HashMap<>();
        body.put("complaint_text", complaintText);
        body.put("location", location != null ? location : "Unspecified");
        body.put("language", language != null ? language : "en");

        try {
            return this.webClient.post()
                    .uri("/predict/full")
                    .contentType(MediaType.APPLICATION_JSON)
                    .bodyValue(body)
                    .retrieve()
                    .bodyToMono(PythonAiResponse.class)
                    .block();
        } catch (Exception e) {
            log.error("Failed to connect to Python ML service: {}. Using deterministic rule-based fallback.", e.getMessage());
            return buildFallbackResponse(complaintText, location);
        }
    }

    private PythonAiResponse buildFallbackResponse(String text, String location) {
        PythonAiResponse fallback = new PythonAiResponse();
        fallback.setComplaint_text(text);
        fallback.setLocation(location != null ? location : "Unspecified");
        fallback.setModel_version("v1.0.0-fallback");

        PythonAiResponse.CategoryResult cat = new PythonAiResponse.CategoryResult("General Grievance", 0.65, "Rule-Fallback");
        fallback.setCategory(cat);

        PythonAiResponse.UrgencyResult urg = new PythonAiResponse.UrgencyResult();
        urg.setPredicted_urgency("Medium");
        urg.setConfidence(0.50);
        urg.setNeeds_human_review(true);
        urg.setSelected_hypothesis("Fallback routine public service issue");
        urg.setRationale("Microservice offline; default medium triage applied.");
        fallback.setUrgency(urg);

        PythonAiResponse.PriorityResult prio = new PythonAiResponse.PriorityResult();
        prio.setPriority_level("P2");
        prio.setPriority_score(2.0);
        prio.setHandling_guidance("Expedited Review (Inspection within 24-48 hours)");
        prio.setTarget_sla_hours(48);
        prio.setNeeds_human_review(true);
        fallback.setPriority(prio);

        return fallback;
    }
}

